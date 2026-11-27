from google import genai
from google.genai import types
import ast
import json
import math
import operator
import os
import re
import socket
import ssl
import time
import urllib.parse
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

# Reads your Gemini API key securely from Render's Environment Variables
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def get_live_weather(city: str = "Mumbai") -> dict:
    """Fetches current temperature and wind speed for a given city."""
    try:
        encoded_city = urllib.parse.quote(city)
        s = chr(47)
        d = chr(46)
        geo_host = f"geocoding-api{d}open-meteo{d}com"
        geo_url = f"https:{s}{s}{geo_host}{s}v1{s}search?name={encoded_city}&count=1&format=json"
        with urllib.request.urlopen(geo_url, timeout=4) as res:
            geo_data = json.loads(res.read().decode())

        if not geo_data.get("results"):
            return {"error": f"Could not find {city}"}

        location = geo_data["results"].pop(0)
        lat, lon = location["latitude"], location["longitude"]

        w_host = f"api{d}open-meteo{d}com"
        weather_url = f"https:{s}{s}{w_host}{s}v1{s}forecast?latitude={lat}&longitude={lon}&current_weather=true"

        with urllib.request.urlopen(weather_url, timeout=4) as res:
            weather_data = json.loads(res.read().decode())

        return {
            "city": location["name"],
            "current_weather": weather_data.get("current_weather"),
        }
    except Exception as e:
        return {"error": str(e)}


# ==========================================
# 1. KNOWLEDGE BASE & CALCULATOR
# ==========================================
knowledge_base = [
    "Hello! I am Study Bot, an A.I assistant built by Abhishek.S. Dolai for Maharashtra State Board Class 10 students.",
    "Newton's Universal Law of Gravitation states that every object attracts every other object with a force directly proportional to the product of their masses and inversely proportional to the square of the distance between them.",
    "Escape velocity on Earth is about 11.2 km/s.",
    "Snell's Law states that the ratio of sin(i) to sin(r) is constant for a given pair of media, known as the refractive index.",
    "Fleming's Left-Hand Rule is used in electric motors, while Fleming's Right-Hand Rule is used in electric generators.",
    "Myopia is corrected using a concave lens, while Hypermetropia is corrected using a convex lens.",
    "Heredity is the transfer of biological characters from one generation to another via genes, discovered by Gregor Mendel.",
    "Darwin's Theory of Natural Selection states that organisms with favorable variations survive and reproduce better.",
    "Quadratic Equation formula: x = (-b ± sqrt(b^2 - 4ac)) / 2a.",
    "Pythagoras Theorem: In a right-angled triangle, hypotenuse^2 = base^2 + height^2.",
    "Trigonometric identity: sin^2(theta) + cos^2(theta) = 1.",
    "India and Brazil are the two countries compared in Maharashtra SSC Class 10 Geography; both are developing federal republics."
]

STOPWORDS = {
    'what', 'is', 'are', 'was', 'were', 'who', 'where', 'when', 'why', 'how',
    'the', 'a', 'an', 'in', 'on', 'of', 'to', 'for', 'and', 'with', 'by',
    'using', 'used', 'about', 'define', 'explain', 'me', 'give'
}

OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}

FUNCTIONS = {
    'sin': lambda x: math.sin(math.radians(x)),
    'cos': lambda x: math.cos(math.radians(x)),
    'tan': lambda x: math.tan(math.radians(x)),
    'sqrt': math.sqrt, 'log': math.log10, 'ln': math.log,
    'abs': abs, 'factorial': lambda x: math.factorial(int(x)),
}

CONSTANTS = {'pi': math.pi, 'e': math.e}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    elif isinstance(node, ast.Name) and node.id in CONSTANTS:
        return CONSTANTS[node.id]
    elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_eval_node(node.operand))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
        return FUNCTIONS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ValueError("Unsupported math")


def try_calculate(text):
    expr = text.lower().replace('×', '*').replace('÷', '/').replace('^', '**')
    expr = re.sub(r'(?<=\d)\s*x\s*(?=\d)', '*', expr)
    expr = re.sub(r'\b(what|is|calculate|solve|find|the|value|of|please)\b', '', expr).replace('?', '').strip()
    if not expr or not any(ch.isdigit() for ch in expr):
        return None
    try:
        res = _eval_node(ast.parse(expr, mode='eval').body)
        if isinstance(res, float):
            res = round(res, 6)
            if res.is_integer():
                res = int(res)
        return f"**Answer:** {res}"
    except Exception:
        return None


def tokenize(text):
    words = re.findall(r'\w+', text.lower())
    return [w for w in words if w not in STOPWORDS]


docs = [tokenize(doc) for doc in knowledge_base]
vocab = set(w for doc in docs for w in doc)
idf = {w: math.log(len(docs) / (1 + sum(1 for doc in docs if w in doc))) + 1 for w in vocab}


def get_tfidf_vector(words):
    counts = Counter(words)
    total = len(words) or 1
    return {w: (counts[w] / total) * idf.get(w, 0) for w in counts}


doc_vectors = [get_tfidf_vector(doc) for doc in docs]


def cosine_sim(v1, v2):
    common = set(v1.keys()) & set(v2.keys())
    dot = sum(v1[w] * v2[w] for w in common)
    n1 = math.sqrt(sum(v ** 2 for v in v1.values()))
    n2 = math.sqrt(sum(v ** 2 for v in v2.values()))
    return dot / (n1 * n2) if n1 and n2 else 0.0


# ==========================================
# 2. LIVE WIKIPEDIA & WEB SEARCH FUNCTIONS
# ==========================================
SSL_CTX = ssl._create_unverified_context()
_orig_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda *args, **kwargs: [
    ai for ai in _orig_getaddrinfo(*args, **kwargs) if next(iter(ai)) == socket.AF_INET
]


def clean_search_topic(query):
    cleaned = re.sub(
        r"^(who|what|where|when|why|how|define|explain|tell me about)('s|\s+is|\s+are|\s+was|\s+were)?\s*(the|a|an)?\s*",
        "",
        query.strip(),
        flags=re.IGNORECASE
    )
    return cleaned.rstrip('?!. ').strip() or query.strip()


def search_wikipedia(query):
    topic = clean_search_topic(query)
    headers = {'User-Agent': 'StudyBot/1.0 (https://example.org; student@example.org)'}
    try:
        params = urllib.parse.urlencode({
            'action': 'query', 'format': 'json', 'prop': 'extracts',
            'exintro': 1, 'explaintext': 1, 'redirects': 1, 'titles': topic
        })
        url = f"https://wikipedia.org?{params}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=4, context=SSL_CTX) as resp:
            data = json.loads(resp.read().decode())
            pages = data.get('query', {}).get('pages', {})
            for pid, page in pages.items():
                if pid != '-1' and page.get('extract'):
                    sentences = page['extract'].split('. ')
                    short_extract = '. '.join(sentences[:2]) + '.'
                    return f"**Wikipedia ({page.get('title', topic)}):**\n\n{short_extract}"
    except Exception:
        pass
    return None


def search_duckduckgo(query):
    topic = clean_search_topic(query)
    try:
        params = urllib.parse.urlencode({'q': topic, 'format': 'json'})
        url = f"https://duckduckgo.com?{params}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=4, context=SSL_CTX) as resp:
            data = json.loads(resp.read().decode())
            abstract = data.get('AbstractText')
            if abstract:
                source = data.get('AbstractSource', 'Web')
                return f"**Web ({source}):**\n\n{abstract}"
    except Exception:
        pass
    return None


def get_ai_response(user_query):
    clean_q = user_query.strip().lower()

    if clean_q in ["hi", "hello", "hey", "thanks", "thank you"]:
        return "Hello! How can I help you with your studies today?"

    if "who made you" in clean_q or "who created you" in clean_q or "your name" in clean_q:
        return knowledge_base[0]

    math_reply = try_calculate(user_query)
    if math_reply:
        return math_reply

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are Study Bot, built by Abhishek.S. Dolai for Maharashtra SSC Class 10 students. "
                    "Give a short, direct 2-3 sentence answer first with key terms in **bold**. "
                    "Only write long explanations or detailed lists if the user explicitly asks for details, steps, or more info. "
                    "When sharing websites, study resources, or papers, always format them as clickable Markdown links like [Title](https://example.com)."
                ),
                tools=[get_live_weather],
                max_output_tokens=300,
                temperature=0.3
            )
        )
        if response.text:
            return response.text
    except Exception as e:
        print("Gemini error:", e)

    try:
        q_vec = get_tfidf_vector(tokenize(user_query))
        best_idx = -1
        best_score = 0.0
        for idx, doc_vec in enumerate(doc_vectors):
            score = cosine_sim(q_vec, doc_vec)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_score >= 0.35 and best_idx != -1:
            return f"**SSC Notes:**\n\n{knowledge_base[best_idx]}"
    except Exception as e:
        print("Local notes fallback skipped:", e)
    return "Sorry, I am offline and couldn't find an answer in my SSC notes."


def stream_ai_response(user_query):
    clean_q = user_query.strip().lower()

    if clean_q in ["hi", "hello", "hey", "thanks", "thank you"]:
        yield "Hello! How can I help you with your studies today?"
        return

    if "who made you" in clean_q or "who created you" in clean_q or "your name" in clean_q or "abhishek" in clean_q:
        yield knowledge_base[0]
        return

    math_reply = try_calculate(user_query)
    if math_reply:
        yield math_reply
        return

    try:
        response = client.models.generate_content_stream(
            model="gemini-3.5-flash-lite",
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are Study Bot, built by Abhishek S. Dolai for Maharashtra SSC Class 10 students. "
                    "Give a short, direct 2-3 sentence answer first with key terms in **bold**. "
                    "Only write long explanations or detailed lists if the user explicitly asks for details, steps, or more info. "
                    "When sharing websites, study resources, or papers, always format them as clickable Markdown links like [Title](https://example.com)."
                ),
                tools=[get_live_weather],
                max_output_tokens=300,
                temperature=0.3
            )
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text
        return
    except Exception as e:
        print("Gemini stream error:", e)

    yield get_ai_response(user_query)


MANIFEST_JSON = json.dumps({
    "name": "Study Bot",
    "short_name": "Study Bot",
    "description": "AI Study Assistant built by Abhishek.S. Dolai for Maharashtra SSC Class 10 students.",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#0d1117",
    "theme_color": "#161b22",
    "icons": [
        {
            "src": "/logo.png",
            "sizes": "192x192",
            "type": "image/png"
        },
        {
            "src": "/logo.png",
            "sizes": "512x512",
            "type": "image/png"
        }
    ]
})

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#161b22">
<title>Study Bot</title>
<link rel="manifest" href="/manifest.json">
<link rel="icon" type="image/png" href="/logo.png">
<link rel="apple-touch-icon" href="/logo.png">
<style>
  body { font-family: sans-serif; background: #0d1117; color: #fff; margin: 0; display: flex; flex-direction: column; height: 100vh; }
  #header { background: #161b22; padding: 15px; text-align: center; font-weight: bold; font-size: 18px; border-bottom: 1px solid #30363d; display: flex; align-items: center; justify-content: center; gap: 10px; }
  #header img { width: 28px; height: 28px; border-radius: 50%; object-fit: cover; }
  #chat { flex: 1; overflow-y: auto; padding: 15px; display: flex; flex-direction: column; gap: 10px; }
  .msg { padding: 12px 16px; border-radius: 14px; max-width: 80%; line-height: 1.5; white-space: pre-wrap; }
  .user { background: #1f6feb; align-self: flex-end; }
  .bot { background: #21262d; align-self: flex-start; border: 1px solid #30363d; }
  .thinking { color: #8b949e; font-style: italic; animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%, 100% { opacity: 0.4; } 50% { opacity: 1; } }
  #input-box { display: flex; padding: 10px; background: #161b22; border-top: 1px solid #30363d; }
  input { flex: 1; padding: 12px; border-radius: 8px; border: 1px solid #30363d; background: #0d1117; color: #fff; font-size: 16px; }
  button { margin-left: 8px; padding: 12px 18px; border: none; border-radius: 8px; background: #238636; color: #fff; font-weight: bold; font-size: 16px; }
</style>
</head>
<body>
  <div id="header">
    <img src="/logo.png" alt="Logo" onerror="this.style.display='none'">
    <span>Study Bot made by Abhishek.S.Dolai</span>
  </div>
  <div id="chat">
    <div class="msg bot">Hi! Ask me any SSC Class 10 question, scientific math problem (e.g., sin(30) + 5), or general topic!</div>
  </div>
  <div id="input-box">
    <input id="q" placeholder="Ask a question..." onkeydown="if(event.key==='Enter') send()">
    <button onclick="send()">Send</button>
  </div>
<script>
async function send() {
  const inp = document.getElementById('q');
  const text = inp.value.trim();
  if (!text) return;
  addMsg(text, 'user');
  inp.value = '';

  const botDiv = addMsg('Thinking...', 'bot thinking');
  const chat = document.getElementById('chat');

  let fullText = '';
  let started = false;

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query: text})
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = decoder.decode(value, { stream: true });
      if (!started) {
        botDiv.classList.remove('thinking');
        started = true;
      }
      fullText += chunk;
      botDiv.innerHTML = formatText(fullText) + ' ▌';
      chat.scrollTop = chat.scrollHeight;
    }
    botDiv.innerHTML = formatText(fullText);
  } catch (err) {
    botDiv.classList.remove('thinking');
    botDiv.textContent = 'Error connecting to server.';
  }
}

function formatText(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\*\*(.*?)\*\*/g, '<b>$1</b>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" style="color: #60a5fa; text-decoration: underline;">$1</a>');
}

function addMsg(text, cls) {
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.textContent = text;
  const chat = document.getElementById('chat');
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}
</script>
</body>
</html>"""


class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/logo.png":
            base_dir = os.path.dirname(os.path.abspath(__file__))
            logo_path = os.path.join(base_dir, "logo.png")
            if os.path.exists(logo_path):
                self.send_response(200)
                self.send_header("Content-type", "image/png")
                self.end_headers()
                with open(logo_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_response(404)
                self.end_headers()
            return

        if self.path == "/manifest.json":
            self.send_response(200)
            self.send_header("Content-type", "application/manifest+json; charset=utf-8")
            self.end_headers()
            self.wfile.write(MANIFEST_JSON.encode("utf-8"))
            return

        self.send_response(200)
        self.send_header("Content-type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path == "/chat":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for chunk in stream_ai_response(body.get("query", "")):
                for char in chunk:
                    self.wfile.write(char.encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.05)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    server = HTTPServer(("0.0.0.0", port), RequestHandler)
    print(f"Study Bot running on port {port}")
    server.serve_forever()
