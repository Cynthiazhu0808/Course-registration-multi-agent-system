from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
from langgraph.graph import StateGraph, END

# === Flask Setup ===
app = Flask(__name__)
CORS(app)

# === Shared State ===
class State(dict):
    pass

# === LangGraph Nodes ===
def load_courses(state: State) -> State:
    """Load all courses from JSON"""
    filepath = os.path.join(os.path.dirname(__file__), "courses.json")
    with open(filepath, "r") as f:
        courses = json.load(f)
    state["courses"] = courses
    return state

def filter_by_major(courses, major):
    return [c for c in courses if major.lower() in c["department"].lower()] if major else courses

def filter_by_interest(courses, interest):
    return [c for c in courses if interest.lower() in c["title"].lower() or interest.lower() in c["description"].lower()] if interest else courses

def filter_by_difficulty(courses, level_str):
    if not level_str:
        return courses
    try:
        level = int(level_str[:3])
        return [c for c in courses if c["code"].split()[1].startswith(str(level))]
    except:
        return courses

def recommend_courses(state: State) -> State:
    """Filter and recommend top courses"""
    user_input = state["input"]
    courses = state["courses"]

    major = user_input.get("major", "")
    interest = user_input.get("interest", "")
    difficulty = user_input.get("difficulty", "")

    # Apply filtering
    filtered = filter_by_major(courses, major)
    filtered = filter_by_interest(filtered, interest)
    filtered = filter_by_difficulty(filtered, difficulty)

    # Return top 5 matches
    state["recommended"] = filtered[:5]
    return state

# === LangGraph Assembly ===
def build_graph():
    builder = StateGraph(State)
    builder.add_node("load_courses", load_courses)
    builder.add_node("recommend_courses", recommend_courses)
    builder.set_entry_point("load_courses")
    builder.add_edge("load_courses", "recommend_courses")
    builder.add_edge("recommend_courses", END)
    return builder.compile()

# === Flask API Route ===
@app.route("/recommend", methods=["POST"])
def recommend():
    user_input = request.get_json()
    graph = build_graph()
    state = {"input": user_input}
    result = graph.invoke(state)
    return jsonify(result["recommended"])

# === Run the App ===
if __name__ == "__main__":
    app.run(debug=True)