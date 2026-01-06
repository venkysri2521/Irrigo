# monitor.py - Watch live data changes
import requests
import time
import json

while True:
    try:
        resp = requests.get("http://localhost:5000/weather/Chennai?crop=rice")
        data = resp.json()
        print(f"[{time.strftime('%H:%M:%S')}] {data['city']} {data['crop_type']}: {data['temperature']}°C -> {data['irrigate_decision']} ({data['confidence_score']})")
        time.sleep(5)
    except KeyboardInterrupt:
        break
