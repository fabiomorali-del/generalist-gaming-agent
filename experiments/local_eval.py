"""Local evaluation: run a game and collect proxy metrics (steps, errors, latency, frame changes)."""
import argparse, json, os, subprocess, sys, time

def run(game, agent, minutes, env):
    cmd = [sys.executable, "-m", "gga.game", "--game", game, "--agent", os.path.abspath(agent), "--minutes", str(minutes)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=minutes*60+120, cwd=os.path.join(os.getcwd(), "kaggle_data"))
    lines = [l for l in r.stdout.splitlines() if l.strip().startswith("{")]
    if lines:
        d = json.loads(lines[-1])
        return d
    return {"error": r.stderr[-500:]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="off_line")
    ap.add_argument("--agent", default="src/agent.py")
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--out", default="local_eval.jsonl")
    args = ap.parse_args()

    env = dict(os.environ)
    env["PLAYWRIGHT_BROWSERS_PATH"] = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")
    env["GGA_HEADLESS"] = "1"
    env["DISPLAY"] = ":0"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.path.join(root, "kaggle_data") + ":" + os.path.join(root, "src") + ":" + os.path.join(root, "src", "public_modules")

    res = run(args.game, args.agent, args.minutes, env)
    rec = {"game": args.game, "agent": args.agent, "minutes": args.minutes, "result": res}
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))

if __name__ == "__main__":
    main()