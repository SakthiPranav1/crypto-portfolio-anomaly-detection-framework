"""Quick WebSocket connection test - tries multiple endpoints."""
import websocket, json, ssl, socket

urls = [
    "wss://stream.binance.com:443/ws/btcusdt@kline_1m",
    "wss://stream.binance.com:9443/ws/btcusdt@kline_1m",
    "wss://data-stream.binance.com/ws/btcusdt@kline_1m",
    "wss://stream.binance.us:9443/ws/btcusdt@kline_1m",
    "wss://stream.binance.us:443/ws/btcusdt@kline_1m",
]

for url in urls:
    print(f"\nTrying {url} ...")
    connected = False
    
    def on_open(ws):
        global connected
        connected = True
        print("  CONNECTED OK")
    
    def on_message(ws, msg):
        d = json.loads(msg)
        k = d.get("k", {})
        print(f"  Got kline event, closed={k.get('x')}")
        ws.close()
    
    def on_error(ws, err):
        print(f"  ERROR: {err}")
    
    def on_close(ws, code, msg):
        print(f"  CLOSED: code={code} msg={msg}")
    
    try:
        ws = websocket.WebSocketApp(url, on_open=on_open, on_message=on_message,
                                    on_error=on_error, on_close=on_close)
        ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE}, 
                       skip_utf8_validation=True,
                       ping_interval=20, ping_timeout=10,
                       sockopt=((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),))
    except Exception as e:
        print(f"  EXCEPTION: {e}")
    
    if connected:
        print(f"\n>>> Working endpoint: {url}")
        break
else:
    print("\nNo Binance WebSocket endpoint is reachable.")
    print("The streaming system will fall back to REST API polling.")
print("Done")
