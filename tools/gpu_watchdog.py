#!/usr/bin/env python3
"""gpu_watchdog.py — vigia a GPU durante treinos longos e ABORTA o treino
antes que ela esquente demais. Escreve log contínuo para auditoria.

Limites (RTX 3050: slowdown 94C, shutdown 97C — usamos margem larga):
  aviso   >= 80C   -> registra
  perigo  >= 86C   -> registra ALTO e mata o treino (SIGTERM, depois SIGKILL)
  falha   -> throttling térmico ativo ou GPU inacessível por N leituras

Uso:  .venv/bin/python gpu_watchdog.py --pid 103438 --max-temp 86 --interval 20
"""
import argparse, os, signal, subprocess, sys, time


def query():
    out = subprocess.run(
        ["nvidia-smi",
         "--query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu,"
         "memory.used,fan.speed,clocks_throttle_reasons.hw_thermal_slowdown",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15)
    if out.returncode != 0:
        return None
    parts = [p.strip() for p in out.stdout.strip().split(",")]
    try:
        return {
            "temp": float(parts[0]),
            "power": parts[1],
            "clock": parts[2],
            "util": parts[3],
            "mem": parts[4],
            "fan": parts[5],
            "thermal_throttle": parts[6].strip() == "Active",
        }
    except (IndexError, ValueError):
        return None


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True, help="PID do treino a vigiar")
    ap.add_argument("--max-temp", type=float, default=86.0)
    ap.add_argument("--warn-temp", type=float, default=80.0)
    ap.add_argument("--interval", type=float, default=20.0)
    ap.add_argument("--log", default="gpu_watchdog.log")
    a = ap.parse_args()

    log = open(a.log, "a", buffering=1)
    t0 = time.time()
    peak = 0.0
    fails = 0

    def rec(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        log.write(line + "\n")
        print(line, flush=True)

    rec(f"=== watchdog iniciado | pid={a.pid} | aviso {a.warn_temp}C | aborta {a.max_temp}C ===")

    while True:
        if not alive(a.pid):
            rec(f"treino (pid {a.pid}) terminou sozinho. Temperatura de pico: {peak}C. Encerrando vigia.")
            break

        s = query()
        if s is None:
            fails += 1
            rec(f"AVISO: nvidia-smi nao respondeu ({fails}/3)")
            if fails >= 3:
                rec("ERRO: GPU inacessivel 3x seguidas.")
                fails = 0
            time.sleep(a.interval)
            continue
        fails = 0
        peak = max(peak, s["temp"])
        mins = (time.time() - t0) / 60

        tag = "ok"
        if s["temp"] >= a.max_temp:
            tag = "PERIGO"
        elif s["temp"] >= a.warn_temp:
            tag = "ALTO"
        elif s["thermal_throttle"]:
            tag = "THROTTLE"

        rec(f"{tag} temp={s['temp']}C pico={peak}C fan={s['fan']}% "
            f"{s['power']}W clock={s['clock']}MHz util={s['util']}% vram={s['mem']}MiB "
            f"| {mins:.0f}min de vigia")

        if s["thermal_throttle"] and s["temp"] < a.max_temp:
            rec("NOTA: throttling termico ATIVO (a GPU se protegeu reduzindo clock — nao e dano).")

        if s["temp"] >= a.max_temp:
            rec(f"!!! ABORTANDO treino: {s['temp']}C >= limite {a.max_temp}C !!!")
            try:
                os.kill(a.pid, signal.SIGTERM)
                time.sleep(20)
                if alive(a.pid):
                    os.kill(a.pid, signal.SIGKILL)
                    rec("SIGKILL enviado apos SIGTERM nao encerrar.")
                else:
                    rec("treino encerrado com SIGTERM (limpo).")
            except (OSError, ProcessLookupError) as e:
                rec(f"falha ao encerrar: {e}")
            rec(f"=== watchdog encerrado por seguranca | pico {peak}C ===")
            break

        time.sleep(a.interval)


if __name__ == "__main__":
    main()
