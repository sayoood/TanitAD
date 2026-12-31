"""A local file server that answers byte ranges, for the rehearsal. rng_serve.py DIR PORT"""
import http.server, os, re, sys
class R(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        p = os.path.join(sys.argv[1], os.path.basename(s.path)); a, b = map(int, re.match(r"bytes=(\d+)-(\d+)", s.headers["Range"]).groups())
        with open(p, "rb") as f: f.seek(a); d = f.read(b - a + 1)
        s.send_response(206); s.send_header("Content-Length", str(len(d))); s.end_headers(); s.wfile.write(d)
    def log_message(s, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), R).serve_forever()
