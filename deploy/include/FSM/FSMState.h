#pragma once

#include <algorithm>
#include <cmath>
#include <mutex>
#include "Types.h"
#include "param.h"
#include "FSM/BaseState.h"
#include "isaaclab/devices/keyboard/keyboard.h"
#include "unitree_joystick_dsl.hpp"

class FSMState : public BaseState
{
public:
    FSMState(int state, std::string state_string)
    : BaseState(state, state_string)
    {
        spdlog::info("Initializing State_{} ...", state_string);

        auto transitions = param::config["FSM"][state_string]["transitions"];

        if(transitions)
        {
            auto transition_map = transitions.as<std::map<std::string, std::string>>();

            for(auto it = transition_map.begin(); it != transition_map.end(); ++it)
            {
                std::string target_fsm = it->first;
                if(!FSMStringMap.right.count(target_fsm))
                {
                    spdlog::warn("FSM State_'{}' not found in FSMStringMap!", target_fsm);
                    continue;
                }

                int fsm_id = FSMStringMap.right.at(target_fsm);

                std::string condition = it->second;
                unitree::common::dsl::Parser p(condition);
                auto ast = p.Parse();
                auto func = unitree::common::dsl::Compile(*ast);
                registered_checks.emplace_back(
                    std::make_pair(
                        [func]()->bool{ return func(FSMState::lowstate->joystick); },
                        fsm_id
                    )
                );
            }
        }

        // register for all states
        registered_checks.emplace_back(
            std::make_pair(
                []()->bool{ return lowstate->isTimeout(); },
                FSMStringMap.right.at("Passive")
            )
        );
    }

    void pre_run() override
    {
        if(keyboard) keyboard->update();

        bool hw_joy_active = false;
        {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            hw_joy_active = !std::all_of(
                lowstate->msg_.wireless_remote().begin(),
                lowstate->msg_.wireless_remote().end(),
                [](uint8_t b) { return b == 0; }
            );
        }

        auto & kb = kb_teleop_();
        if(hw_joy_active)
        {
            kb.reset();
            lowstate->update();
        }
        else
        {
            if(keyboard && keyboard->on_pressed)
            {
                kb.handle_key(keyboard->key());
            }

            unitree::common::REMOTE_DATA_RX kb_key{};
            kb.fill_remote(kb_key);
            lowstate->joystick.extract(kb_key);
        }

        lowcmd->lock();
    }

    void post_run() override
    {
        lowcmd->unlockAndPublish();
    }

    static std::unique_ptr<LowCmd_t> lowcmd;
    static std::shared_ptr<LowState_t> lowstate;
    static std::shared_ptr<Keyboard> keyboard;

private:
    struct KeyboardTeleop
    {
        enum class Pulse { None, FixStand, Velocity, Passive };
        Pulse pulse = Pulse::None;
        int pulse_ticks = 0;
        float vx_norm = 0.0f;
        float vy_norm = 0.0f;
        float wz_norm = 0.0f;

        void reset()
        {
            pulse = Pulse::None;
            pulse_ticks = 0;
            vx_norm = vy_norm = wz_norm = 0.0f;
        }

        void handle_key(const std::string & k)
        {
            if(k == "1") {
                pulse = Pulse::FixStand;
                pulse_ticks = 80;
                vx_norm = vy_norm = wz_norm = 0.0f;
                spdlog::info("[Keyboard] -> FixStand (L2 + Up)");
            } else if(k == "2") {
                pulse = Pulse::Velocity;
                pulse_ticks = 80;
                spdlog::info("[Keyboard] -> Velocity (R2 + A)");
            } else if(k == "0") {
                pulse = Pulse::Passive;
                pulse_ticks = 80;
                vx_norm = vy_norm = wz_norm = 0.0f;
                spdlog::info("[Keyboard] -> Passive (L2 + B)");
            } else if(k == "w") {
                vx_norm = std::clamp(vx_norm + 0.25f, -1.0f, 1.0f);
                spdlog::info("[Keyboard] stick: ly={:.2f} lx={:.2f} rx={:.2f}", vx_norm, -vy_norm, -wz_norm);
            } else if(k == "s") {
                vx_norm = std::clamp(vx_norm - 0.25f, -1.0f, 1.0f);
                spdlog::info("[Keyboard] stick: ly={:.2f} lx={:.2f} rx={:.2f}", vx_norm, -vy_norm, -wz_norm);
            } else if(k == "a") {
                vy_norm = std::clamp(vy_norm + 0.25f, -1.0f, 1.0f);
                spdlog::info("[Keyboard] stick: ly={:.2f} lx={:.2f} rx={:.2f}", vx_norm, -vy_norm, -wz_norm);
            } else if(k == "d") {
                vy_norm = std::clamp(vy_norm - 0.25f, -1.0f, 1.0f);
                spdlog::info("[Keyboard] stick: ly={:.2f} lx={:.2f} rx={:.2f}", vx_norm, -vy_norm, -wz_norm);
            } else if(k == "q") {
                wz_norm = std::clamp(wz_norm + 0.25f, -1.0f, 1.0f);
                spdlog::info("[Keyboard] stick: ly={:.2f} lx={:.2f} rx={:.2f}", vx_norm, -vy_norm, -wz_norm);
            } else if(k == "e") {
                wz_norm = std::clamp(wz_norm - 0.25f, -1.0f, 1.0f);
                spdlog::info("[Keyboard] stick: ly={:.2f} lx={:.2f} rx={:.2f}", vx_norm, -vy_norm, -wz_norm);
            } else if(k == " " || k == "x") {
                vx_norm = vy_norm = wz_norm = 0.0f;
                spdlog::info("[Keyboard] STOP stick: 0.00");
            }
        }

        void fill_remote(unitree::common::REMOTE_DATA_RX & out)
        {
            out.RF_RX.ly = vx_norm;
            out.RF_RX.lx = -vy_norm;
            out.RF_RX.rx = -wz_norm;

            if(pulse_ticks > 0)
            {
                // Hold Axis triggers (LT/RT) long enough for Axis smoothing before trigger button.
                switch(pulse)
                {
                    case Pulse::FixStand:
                        out.RF_RX.btn.components.L2 = 1;
                        if(pulse_ticks <= 40) out.RF_RX.btn.components.up = 1;
                        break;
                    case Pulse::Velocity:
                        out.RF_RX.btn.components.R2 = 1;
                        if(pulse_ticks <= 40) out.RF_RX.btn.components.A = 1;
                        break;
                    case Pulse::Passive:
                        out.RF_RX.btn.components.L2 = 1;
                        if(pulse_ticks <= 40) out.RF_RX.btn.components.B = 1;
                        break;
                    default:
                        break;
                }
                --pulse_ticks;
                if(pulse_ticks == 0) pulse = Pulse::None;
            }
        }
    };

    static KeyboardTeleop & kb_teleop_()
    {
        static KeyboardTeleop instance;
        return instance;
    }
};
