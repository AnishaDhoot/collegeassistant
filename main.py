import sys
import re

sys.stdout.reconfigure(encoding="utf-8")

_ANSI = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

class _PlainStdout:
    def __init__(self, stream):
        self._s = stream
    def write(self, text):
        self._s.write(_ANSI.sub("", text))
    def flush(self):
        self._s.flush()
    def isatty(self):
        
        return False
    @property
    def encoding(self):
        return self._s.encoding

sys.stdout = _PlainStdout(sys.stdout)

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor


# ─────────────────────────────────────────────
# Tool 1: Attendance Calculator
# ─────────────────────────────────────────────
@tool
def attendance_calculator(total_classes: int, attended_classes: int) -> str:
    """
    Calculate attendance percentage and exam eligibility status.
    Inputs: total_classes (int), attended_classes (int).
    Rule: Attendance >= 75% is Eligible for Exam, < 75% is Not Eligible.
    """
    percentage = (attended_classes / total_classes) * 100
    eligibility = "Eligible for Exam" if percentage >= 75 else "Not Eligible for Exam"
    return (
        f"Attendance Percentage : {percentage:.2f}%\n"
        f"Exam Eligibility Status : {eligibility}"
    )


# ─────────────────────────────────────────────
# Tool 2: Result Calculator
# ─────────────────────────────────────────────
@tool
def result_calculator(
    mark1: float,
    mark2: float,
    mark3: float,
    mark4: float,
    mark5: float,
) -> str:
    """
    Calculate average marks, grade, and pass/fail status for 5 subjects.
    Inputs: mark1, mark2, mark3, mark4, mark5 (float each, one per subject).
    Grade: A>=90, B=75-89, C=60-74, D<60. Pass if average >= 50.
    """
    average = (mark1 + mark2 + mark3 + mark4 + mark5) / 5
    if average >= 90:
        grade = "A"
    elif average >= 75:
        grade = "B"
    elif average >= 60:
        grade = "C"
    else:
        grade = "D"
    status = "Pass \n" if average >= 50 else "Fail"
    return (
        f"Average Marks : {average:.2f}\n"
        f"Grade         : {grade}\n"
        f"Pass/Fail Status : {status}"
    )


# ─────────────────────────────────────────────
# Tool 3: Fee Balance Calculator
# ─────────────────────────────────────────────
@tool
def fee_balance_calculator(total_course_fee: float, amount_paid: float) -> str:
    """
    Calculate pending course fee amount.
    Inputs: total_course_fee (float), amount_paid (float).
    Output: Pending Fee Amount.
    """
    pending = total_course_fee - amount_paid
    if pending <= 0:
        if pending == 0:
            return "Pending Fee Amount : ₹0.00 (Fee fully paid)\n"
        return f"Pending Fee Amount : ₹0.00 (Fee fully paid, excess paid: ₹{abs(pending):.2f} \n)"
    return f"Pending Fee Amount : ₹{pending:.2f}\n"


# ─────────────────────────────────────────────
# Tool 4: Library Fine Calculator
# ─────────────────────────────────────────────
@tool
def library_fine_calculator(delayed_days: int) -> str:
    """
    Calculate library fine for delayed book return.
    Input: delayed_days (int) — number of days the book was returned late.
    Rule: Fine = Rs.5 x delayed_days.
    """
    if delayed_days <= 0:
        return "Fine Amount : ₹0 (No delay, book returned on time)"
    fine = 5 * delayed_days
    return f"Fine Amount : ₹{fine} (= ₹5 x {delayed_days} days)"


# ─────────────────────────────────────────────
# Tool 5: Hostel Fee Calculator
# ─────────────────────────────────────────────
@tool
def hostel_fee_calculator(monthly_hostel_fee: float, months_stayed: int) -> str:
    """
    Calculate total hostel fee.
    Inputs: monthly_hostel_fee (float), months_stayed (int).
    Output: Total Hostel Fee.
    """
    total = monthly_hostel_fee * months_stayed
    return f"Total Hostel Fee : ₹{total:.2f}\n"


# ─────────────────────────────────────────────
# Bonus Tool: Student Information
# ─────────────────────────────────────────────
@tool
def student_info(student_id: str) -> str:
    """
    Retrieve student details from the college database using Student ID.
    Input: student_id (str) — e.g. S001, S002, S003.
    """
    students = {
        "S001": {"Name": "Alice Sharma",  "Branch": "CSE", "Year": 3, "CGPA": 8.9},
        "S002": {"Name": "Bob Mehta",     "Branch": "ECE", "Year": 2, "CGPA": 7.4},
        "S003": {"Name": "Charlie Verma", "Branch": "IT",  "Year": 4, "CGPA": 9.2},
    }
    sid = student_id.strip().upper()
    if sid in students:
        s = students[sid]
        return (
            f"Student ID : {sid}\n"
            f"Name       : {s['Name']}\n"
            f"Branch     : {s['Branch']}\n"
            f"Year       : {s['Year']}\n"
            f"CGPA       : {s['CGPA']}"
        )
    return f"No student found with ID '{student_id}'."


# ─────────────────────────────────────────────
# Agent Setup
# ─────────────────────────────────────────────
tools = [
    attendance_calculator,
    result_calculator,
    fee_balance_calculator,
    library_fine_calculator,
    hostel_fee_calculator,
    student_info,
]


llm = ChatOllama(model="qwen2.5:7b", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful College Assistant. You have access to several tools "
        "for attendance, results, fees, library fines, hostel fees, and student "
        "information.\n\n"
        "IMPORTANT INSTRUCTIONS:\n"
        "1. Carefully read the user's question and identify ALL pieces of "
        "information being asked for.\n"
        "2. If the question requires MULTIPLE calculations (for example, "
        "attendance status AND grade AND pending fee in the same message), "
        "you MUST call the corresponding tool for EACH calculation separately "
        "before giving your final answer. Do not skip any tool calls.\n"
        "3. After all required tools have been called, combine their results "
        "into a single, clearly organized final response using numbered points "
        "or labeled sections (one section per requested item).\n"
        "4. Always use the exact numbers provided by the user when calling tools.\n"
        "5. Do not perform calculations yourself — always use the provided tools.",
    ),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10,
)


# ─────────────────────────────────────────────
# Interactive Chat Loop
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("        AI-Powered College Assistant")
    print("=" * 70)
    print("You can ask about:")
    print("  - Attendance & exam eligibility")
    print("  - Marks, grade, and pass/fail result")
    print("  - Pending course fee")
    print("  - Library fine for late returns")
    print("  - Hostel fee calculation")
    print("  - Student details (by Student ID: S001, S002, S003)")
    print("\nType 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        print()
        result = agent_executor.invoke({"input": user_input})
        print("\nAssistant:", result["output"])
        print()