from concurrent.futures import ThreadPoolExecutor
from flask import Flask, request, jsonify
from index_manager import FaissIndexManager
import config

app = Flask(__name__)

manager = FaissIndexManager()

executor = ThreadPoolExecutor(max_workers=4)


@app.route("/ingest", methods=["POST"])
def ingest():
    data = request.get_json(force=True)
    if not data or "snippets" not in data:
        return jsonify({"error": "Missing 'snippets' field"}), 400

    snippets = data["snippets"]
    if not isinstance(snippets, list) or len(snippets) == 0:
        return jsonify({"error": "'snippets' must be a non-empty list"}), 400

    for s in snippets:
        if "content" not in s:
            return jsonify({"error": "Each snippet must have a 'content' field"}), 400

    count = manager.ingest(snippets)
    return jsonify({"status": "ok", "indexed": count, "total": manager.total_count}), 200


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json(force=True)
    if not data or "query" not in data:
        return jsonify({"error": "Missing 'query' field"}), 400

    query = data["query"]
    top_k = data.get("top_k", config.TOP_K)
    top_k = min(max(1, top_k), 50)

    results = manager.search(query, top_k=top_k)
    return jsonify({"query": query, "results": results, "total": len(results)}), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "total_indexed": manager.total_count}), 200


@app.route("/status", methods=["GET"])
def status():
    return jsonify(manager.get_status()), 200


if __name__ == "__main__":
    from werkzeug.serving import make_server
    import threading

    server = make_server(config.HOST, config.PORT, app, threaded=True)
    print(f"Semantic search service starting on {config.HOST}:{config.PORT}")
    print(f"Indexed documents: {manager.total_count}")

    server.serve_forever()
