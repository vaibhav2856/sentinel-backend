"""Local serial bridge: mirrors the cloud engine's Arduino state to a USB-connected board."""
import argparse
import time
import requests
import serial

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", required=True, help="Vercel gateway URL, e.g. https://sentinel-gateway.vercel.app")
    parser.add_argument("--port", required=True, help="Local serial port, e.g. COM3")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--interval", type=float, default=0.25)
    args = parser.parse_args()
    base = args.api.rstrip("/")
    ser = serial.Serial(args.port, args.baud, timeout=0.1, write_timeout=1)
    time.sleep(2.0)
    last_sent = None
    print(f"SENTINEL Arduino bridge connected: {args.port} @ {args.baud}")
    try:
        while True:
            try:
                status_res = requests.get(f"{base}/api/status", timeout=5)
                status_res.raise_for_status()
                metrics = status_res.json().get("metrics", {})
                code = str(metrics.get("arduino_sent", "0"))
                if code not in {"0", "1", "2", "3"}:
                    code = "0"
                if code != last_sent:
                    ser.write((code + "\n").encode("ascii"))
                    ser.flush()
                    last_sent = code

                while ser.in_waiting:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        requests.post(
                            f"{base}/api/arduino/bridge",
                            json={"returned": line},
                            timeout=5,
                        ).raise_for_status()
                        print("Arduino:", line)
            except requests.RequestException as exc:
                print("Gateway connection problem:", exc)
            except serial.SerialException as exc:
                print("Serial connection problem:", exc)
                raise
            time.sleep(max(0.1, args.interval))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.write(b"0\n")
            ser.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
