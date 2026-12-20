extends Node2D
## Configures every table in the training scene before the game starts.
##
## mode: "random"   agent vs random mover
##       "bot"      agent vs scripted bot (bot_speed = difficulty)
##       "selfplay" both sides are learning agents (shared policy)
##       "mixed"    a blend of all three, so the agent can't overfit to one opponent
##       "chase"    stage 1: opponent stands still, puck starts motionless on the agent's half; win = hit it forward
##       "idle"     the opponent stands still, normal kickoff (a yardstick: how fast can you score on a statue?)
##
## Overridable from Python / the command line (exported builds): HOCKEY_OPPONENT, HOCKEY_BOT_SPEED,
## HOCKEY_SHAPING environment variables, or --opponent=bot --bot_speed=0.6 --shaping=0.5

@export_enum("random", "bot", "selfplay", "mixed", "chase", "idle") var mode := "random"
@export_range(0.2, 1.0) var bot_speed := 0.5
@export var shaping := 1.0


func _enter_tree() -> void:
    var args := _parse_args()
    var m: String = str(args.get("opponent", mode))
    var bs := float(args.get("bot_speed", bot_speed))
    var sh := float(args.get("shaping", shaping))
    var rnd := str(args.get("serve_random", "0")) in ["1", "true", "True"]
    var hist := str(args.get("obs_history", "0")) in ["1", "true", "True"]
    var wg := float(args.get("guard", "0"))
    var rf := float(args.get("random_frac", "0.4"))
    var nf := float(args.get("near_frac", "0.5"))
    var i := 0
    for node in get_children():
        if not (node is AirHockeyTable):
            continue
        var sim := node as AirHockeyTable
        sim.goal_pause = 0.0
        sim.serve_random = rnd and m != "chase"
        sim.random_frac = rf
        sim.near_frac = nf
        sim.print_goals = false
        sim.left_control = AirHockeyTable.Controller.EXTERNAL
        match m:
            "bot":
                sim.right_control = AirHockeyTable.Controller.BOT
                sim.bot_speed = bs
            "selfplay":
                sim.right_control = AirHockeyTable.Controller.EXTERNAL
            "chase":
                sim.right_control = AirHockeyTable.Controller.IDLE
                sim.chase_mode = true
            "idle":
                sim.right_control = AirHockeyTable.Controller.IDLE
            "mixed":
                match i % 4:
                    0, 1:
                        sim.right_control = AirHockeyTable.Controller.EXTERNAL
                    2:
                        sim.right_control = AirHockeyTable.Controller.BOT
                        sim.bot_speed = bs
                    _:
                        sim.right_control = AirHockeyTable.Controller.RANDOM
            _:
                sim.right_control = AirHockeyTable.Controller.RANDOM
        for child in sim.get_children():
            child.set("shaping_scale", sh)
            child.set("w_guard", wg)
            child.set("obs_history", hist)
        i += 1
    print("[train] mode=%s bot_speed=%.2f shaping=%.2f serve_random=%s (random %.2f, near %.2f) guard=%.2f obs_history=%s tables=%d" % [m, bs, sh, rnd, rf, nf, wg, hist, i])


func _parse_args() -> Dictionary:
    var d := {}
    # 1) environment variables (set by train_sb3.py, inherited by the Godot process)
    for key in ["opponent", "bot_speed", "shaping", "serve_random", "random_frac", "near_frac", "guard", "obs_history"]:
        var v := OS.get_environment("HOCKEY_" + key.to_upper())
        if v != "":
            d[key] = v
    # 2) command line: --opponent=bot --bot_speed=0.6 --shaping=0.5 (wins over environment variables)
    for a in OS.get_cmdline_args():
        if a.begins_with("--") and a.contains("="):
            var kv := a.trim_prefix("--").split("=", true, 1)
            d[kv[0]] = kv[1]
    return d
