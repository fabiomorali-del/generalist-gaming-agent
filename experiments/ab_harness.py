"""Paired A/B harness for GGA: run two agents on the same games, interleaved, log results."""
import argparse, subprocess, json, os, time, sys

GAMES = ["off_line", "asteroid_capitalist", "blarglike", "cavebots"]

def run_one(game, agent, minutes, env):
    agent_abs = os.path.abspath(agent)
    cmd = [sys.executable, "-m", "gga.game", "--game", game, "--agent", agent_abs, "--minutes", str(minutes)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=minutes*60+120, cwd=os.path.join(os.getcwd(), "kaggle_data"))
    # parse last JSON line
    lines = [l for l in r.stdout.splitlines() if l.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else {"error": r.stderr[-500:]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-a", required=True)
    ap.add_argument("--agent-b", required=True)
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", default="ab_results.jsonl")
    args = ap.parse_args()

    env_base = dict(os.environ)
    env_base["PLAYWRIGHT_BROWSERS_PATH"] = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")
    env_base["GGA_HEADLESS"] = "1"
    env_base["DISPLAY"] = ":0"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_base["PYTHONPATH"] = os.path.join(root, "kaggle_data") + ":" + os.path.join(root, "src") + ":" + os.path.join(root, "src", "public_modules")

    with open(args.out, "a") as f:
        for rep in range(args.repeats):
            for game in GAMES:
                for label, agent in (("A", args.agent_a), ("B", args.agent_b)):
                    env = dict(env_base)
                    res = run_one(game, agent, args.minutes, env)
                    rec = {"rep": rep, "game": game, "label": label, "agent": agent, "result": res}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(rec["game"], label, res.get("steps"), res.get("action_error_count"))
    print("done")

if __name__ == "__main__":
    main()