"""Runner: python run.py <timeout_s> script.py [args...]  -- runs in a subprocess with timeout and a 4 GB RSS watchdog."""
import subprocess, sys, time, os
try:
    import psutil
except ImportError:
    psutil = None
timeout = float(sys.argv[1]); cmd = [sys.executable, '-u', '-X', 'utf8'] + sys.argv[2:]
env = dict(os.environ); env['PYTHONPATH'] = r'C:\Users\ireal\AppData\Local\Temp\claude\s\082580099183\scratchpad\pkg_snapshot'
env['PYTHONIOENCODING'] = 'utf-8'
p = subprocess.Popen(cmd, env=env)
t0 = time.time(); peak = 0
while True:
    rc = p.poll()
    if rc is not None: break
    if psutil:
        try:
            rss = psutil.Process(p.pid).memory_info().rss
            for ch in psutil.Process(p.pid).children(recursive=True): rss += ch.memory_info().rss
            peak = max(peak, rss)
            if rss > 4 * 2**30:
                p.kill(); print(f'[runner] KILLED: memory {rss/2**30:.2f} GB', flush=True); rc = -9; break
        except Exception: pass
    if time.time() - t0 > timeout:
        p.kill(); print(f'[runner] KILLED: timeout {timeout}s', flush=True); rc = -1; break
    time.sleep(0.2)
print(f'[runner] rc={rc} time={time.time()-t0:.1f}s peak={peak/2**20:.0f}MB', flush=True)
