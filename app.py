from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableLambda
from typing import TypedDict, List
import os
import json
import logging
import logging.handlers
from threading import local
from datetime import datetime

load_dotenv(".env", override=True)

llm = ChatOpenAI(model_name="meta-llama/Llama-3.3-70B-Instruct", temperature=0)

filepath = os.path.join(os.path.dirname(__file__), "courses.json")
with open(filepath, "r") as f:
    courses_data = json.load(f)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Thread-local storage for logs
thread_local = local()

class CustomLogHandler(logging.Handler):
    """Custom log handler to capture logs for frontend display"""
    def emit(self, record):
        if not hasattr(thread_local, 'logs'):
            thread_local.logs = []
        
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S'),
            'level': record.levelname,
            'message': record.getMessage(),
            'module': record.name
        }
        thread_local.logs.append(log_entry)

# Add custom handler to logger
custom_handler = CustomLogHandler()
logger.addHandler(custom_handler)

def get_thread_logs():
    """Get logs from current thread"""
    if hasattr(thread_local, 'logs'):
        return thread_local.logs
    return []

def clear_thread_logs():
    """Clear logs from current thread"""
    if hasattr(thread_local, 'logs'):
        thread_local.logs = []

class State(TypedDict):
    major: str
    interest: str
    distribution: str 
    difficulty: str
    goal: str
    courses: List[dict]
    raw_recommendations: str
    recommendations: str
    selected_schedule: str
    registration_result: str
    next_action: str

def supervisor_node(state: State) -> State:
    
    if state.get("registration_result"):
        logger.info("routing to END")
        return {**state, "next_action": "end"}
    
    if state.get("selected_schedule") and not state.get("registration_result"):
        logger.info("routing to registration_agent")
        return {**state, "next_action": "registration_agent"}
    
    if state.get("recommendations") and not state.get("selected_schedule"):
        logger.info("waiting for selection")
        return {**state, "next_action": "wait_for_selection"}
    
    if state.get("raw_recommendations") and not state.get("recommendations"):
        logger.info("routing to schedule_cleaner")
        return {**state, "next_action": "schedule_cleaner"}
    
    logger.info("routing to course_plan_agent")
    return {**state, "next_action": "course_plan_agent"}

def course_planning_node(state: State) -> State:
    
    logger.info("=== Course Planning Node Started ===")
    
    prompt = f"""
    You are a university course planning assistant. Based on the student's preferences, recommend courses and create schedules.

    Student Information:
    - Major: {state['major']}
    - Level of difficulty for major courses: {state['difficulty']}
    - Field of Interest: {state['interest']}
    - Career Goal: {state['goal']}
    - Distribution requirements to complete: {state['distribution']}

    Available Courses:
    {json.dumps(state['courses'], indent=2)}

    Please provide:
    create 2 different course schedules, each containing exactly 5 courses with:
       - No time conflicts (you should triple check there are no time conflicts)
       - Available seats (seats > 0)
       - at least 1 to 2 major courses and ideally 1 course that fulfills distribution requirement
       - Clearly label each schedule as "Schedule 1", "Schedule 2"

    check again if the seats are full
    Check again if the 2 schedules have time conflict!!!, if there is a schedule with time overlap, revise it
    Check one more time detailedly if any revised schedule has time overlap, keep revising the schedule until no schedule with no time overlap
    if you tried numerous times and still couldn't figure one schedule out, output schedule unavailable
    note that courses like TTh 1:00-2:30 PM and TTh 2:00-3:30 PM are considerred overlapped, check the end time and start time carefully
    Format your response clearly with course details and separate schedule options
    """
    
    logger.info("Sending request to LLM for course recommendations")
    
    response = llm.invoke(prompt)
    logger.info("LLM response received successfully, routing back to supervisor")
    
    return {**state, "raw_recommendations": response.content, "next_action": "schedule_cleaner"}

def schedule_cleaner_node(state: State) -> State:
    
    logger.info("=== Schedule Cleaner Node Started ===")
    
    prompt = f"""
    You are a text processing assistant. Please clean up the following course recommendation text by extracting ONLY the final revised schedules and the course recommendations list. Remove any intermediate revision steps, conflict descriptions, or "replacing with" explanations.

    Original text:
    {state.get('raw_recommendations', '')}

    Please provide a clean output that includes:
    1. Only the final Schedule 1 with its 5 courses
    2. Only the final Schedule 2 with its 5 courses

    Do not include any text about conflicts, replacements, or revision processes. Only show the clean, final schedules.
    """
    
    logger.info("Sending request to LLM for schedule cleaning")
    response = llm.invoke(prompt)
    logger.info("Schedule cleaning completed successfully, routing back to supervisor")
    
    return {**state, "recommendations": response.content, "next_action": "wait_for_selection"}

def registration_node(state: State) -> State:
    
    logger.info("=== Registration Node Started ===")
    logger.info(f"Selected schedule: {state.get('selected_schedule', 'None')}")
    
    if not state.get("selected_schedule"):
        logger.error("No schedule selected for registration")
        return {**state, "registration_result": "Error: No schedule selected"}
    
    prompt = f"""
    You are a course registration assistant. The student has selected: {state['selected_schedule']}
    
    From the previous recommendations:
    {state.get('recommendations', '')}
    
    Please:
    1. Extract the specific courses from the selected schedule
    2. Simulate the registration process
    3. Provide a confirmation message with the registered courses
    4. Include course codes, names, and times for the registered courses, check if there are any time conflicts
    
    Format as a clear confirmation message.
    """
    
    logger.info("Processing course registration")
    response = llm.invoke(prompt)
    logger.info("Registration completed, routing back to supervisor")
    
    return {**state, "registration_result": response.content, "next_action": "end"}

def route_supervisor(state: State) -> str:
    """Router function for the supervisor node"""
    next_action = state.get("next_action", "course_plan_agent")
    logger.info(f"Routing to {next_action}")
    
    if next_action == "end" or next_action == "wait_for_selection":
        return END
    else:
        return next_action

workflow = StateGraph(State)

workflow.add_node("supervisor", RunnableLambda(supervisor_node))
workflow.add_node("course_plan_agent", RunnableLambda(course_planning_node))
workflow.add_node("schedule_cleaner", RunnableLambda(schedule_cleaner_node))
workflow.add_node("registration_agent", RunnableLambda(registration_node))

workflow.set_entry_point("supervisor")

workflow.add_conditional_edges(
    "supervisor",
    route_supervisor,
    {
        "course_plan_agent": "course_plan_agent",
        "schedule_cleaner": "schedule_cleaner",
        "registration_agent": "registration_agent",
        END: END 
    }
)

workflow.add_edge("course_plan_agent", "supervisor")
workflow.add_edge("schedule_cleaner", "supervisor")
workflow.add_edge("registration_agent", "supervisor")

planner = workflow.compile()

app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('demo.html')

@app.route('/api/plan-courses', methods=['POST'])
def plan_courses():
    try:
        # Clear previous logs
        clear_thread_logs()
        
        # Check if request has JSON data
        if not request.is_json:
            logger.error("Request is not JSON")
            return jsonify({"error": "Request must be JSON", "logs": []}), 400
        
        data = request.json
        if not data:
            logger.error("Empty JSON data received")
            return jsonify({"error": "Empty request data", "logs": []}), 400
            
        logger.info("=== New Course Planning Request Started ===")
        
        # Validate required fields
        major = data.get('major', '').strip()
        if not major:
            logger.error("Major field is required")
            logs = get_thread_logs()
            return jsonify({"error": "Major field is required", "logs": logs}), 400
        
        initial_state = {
            "major": major,
            "interest": data.get('interest', ''),
            "distribution": data.get('distribution', ''),
            "difficulty": data.get('difficulty', ''),
            "goal": data.get('goal', ''),
            "courses": courses_data,
            "raw_recommendations": "",
            "recommendations": "",
            "selected_schedule": "",
            "registration_result": "",
            "next_action": ""
        }
        
        result = planner.invoke(initial_state)
        
        # Get logs from this thread
        logs = get_thread_logs()
        
        return jsonify({
            "recommendations": result.get("recommendations", ""),
            "status": "awaiting_selection",
            "logs": logs
        })
        
    except Exception as e:
        logger.error(f"Error in course planning: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        logs = get_thread_logs()
        return jsonify({
            "error": str(e),
            "logs": logs
        }), 500

@app.route('/api/register-schedule', methods=['POST'])
def register_schedule():
    try:
        # Clear previous logs
        clear_thread_logs()
        
        # Check if request has JSON data
        if not request.is_json:
            logger.error("Request is not JSON")
            return jsonify({"error": "Request must be JSON", "logs": []}), 400
        
        data = request.json
        if not data:
            logger.error("Empty JSON data received")
            return jsonify({"error": "Empty request data", "logs": []}), 400
            
        logger.info("=== New Schedule Registration Request Started ===")
        
        # Validate required fields
        selected_schedule = data.get('selected_schedule', '').strip()
        if not selected_schedule:
            logger.error("Selected schedule is required")
            logs = get_thread_logs()
            return jsonify({"error": "Selected schedule is required", "logs": logs}), 400
        
        state = {
            "major": data.get('major', ''),
            "interest": data.get('interest', ''),
            "distribution": data.get('distribution', ''),
            "difficulty": data.get('difficulty', ''),
            "goal": data.get('goal', ''),
            "courses": courses_data,
            "raw_recommendations": "",
            "recommendations": data.get('recommendations', ''),
            "selected_schedule": selected_schedule,
            "registration_result": "",
            "next_action": "registration_agent"
        }
        
        result = planner.invoke(state)
        logger.info("Registration successful")
        
        # Get logs from this thread
        logs = get_thread_logs()
        
        return jsonify({
            "registration_result": result.get("registration_result", ""),
            "status": "completed",
            "logs": logs
        })
        
    except Exception as e:
        logger.error(f"Error in schedule registration: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        logs = get_thread_logs()
        return jsonify({
            "error": str(e),
            "logs": logs
        }), 500

@app.route('/api/test', methods=['GET'])
def test():
    """Simple test endpoint to verify API is working"""
    return jsonify({"status": "ok", "message": "API is working"})

@app.route('/api/resolve-course-id', methods=['POST'])
def resolve_course_id():
    """Helper endpoint to resolve course codes to IDs"""
    data = request.json
    course_code = data.get("courseCode", "").upper()
    
    try:
        matches = [c["id"] for c in courses_data if c["code"].upper() == course_code]
        return jsonify({"courseIds": matches})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)