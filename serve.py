"""Запуск прежней CUDA-модели без изменения файлов прошлых работ."""
import hashlib
import socket
import subprocess
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parent
server = root.parent / "Лаба 4" / ".cuda" / "llama-server.exe"
model = root.parent / "Лаба 1" / "models" / "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
with socket.socket() as test:
    if test.connect_ex(("127.0.0.1", 8084)) == 0:
        raise SystemExit("Порт 8084 уже занят; чужой сервер не изменяется.")
expected = "2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e"
with model.open("rb") as file:
    if hashlib.file_digest(file, "sha256").hexdigest() != expected:
        raise SystemExit("Другие веса модели")
args = [str(server), "-m", str(model), "-c", "16384", "-np", "1",
        "-ngl", "99", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-b", "768", "-ub", "192", "-t", "6", "--jinja", "--no-context-shift",
        "--host", "127.0.0.1", "--port", "8084", "-a", "Qwen3-4B-Instruct-2507"]
logs = root / ".local" / "server"
logs.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
with (logs / f"{stamp}.out.log").open("xb") as out, (logs / f"{stamp}.err.log").open("xb") as err:
    process = subprocess.Popen(args, cwd=server.parent, stdout=out, stderr=err,
                               creationflags=subprocess.CREATE_NO_WINDOW)
print("PID", process.pid, "port 8084; logs", logs)
