from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
import os

# Set your Google API key
os.environ["GOOGLE_API_KEY"] = "your-google-api-key-here"

# ==================== QUERY TOOLS ====================
# These tools return data for LLM to include in response

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city by calling third-party API"""
    # Simulate third-party API call
    print(f"[API CALL] Fetching weather data for {city}...")
    
    # Mock weather data (replace with actual API call)
    weather_data = {
        "New York": "72°F, sunny with light winds",
        "London": "65°F, cloudy with chance of rain", 
        "Tokyo": "78°F, rainy and humid",
        "Paris": "68°F, partly cloudy",
        "Mumbai": "85°F, hot and humid"
    }
    
    result = weather_data.get(city, f"Weather data not available for {city}")
    return result

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression safely"""
    try:
        # Basic safety check
        allowed_chars = set('0123456789+-*/().% ')
        if not all(c in allowed_chars for c in expression):
            return "Invalid expression - only basic math operations allowed"
        
        result = eval(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error calculating {expression}: {str(e)}"

# ==================== ACTION TOOLS ====================
# These tools perform operations and return confirmation only

@tool  
def add_row(table: str, data: str) -> str:
    """Add a new row to a database table"""
    # Abstract implementation - replace with actual database logic
    print(f"[ACTION] Executing: INSERT INTO {table} VALUES ({data})")
    
    # This is where you'd implement:
    # - Database connection
    # - SQL INSERT query
    # - Error handling
    # - Transaction management
    
    # For now, just simulate the action
    return f"Successfully added row to '{table}' table"

@tool
def send_email(to: str, subject: str, message: str) -> str:
    """Send an email notification"""
    # Abstract implementation - replace with actual email service
    print(f"[ACTION] Sending email to {to}")
    print(f"[ACTION] Subject: {subject}")
    print(f"[ACTION] Message: {message[:50]}...")
    
    # This is where you'd implement:
    # - Email service integration (SendGrid, AWS SES, etc.)
    # - SMTP configuration
    # - Email formatting
    # - Delivery confirmation
    
    # For now, just simulate the action
    return f"Email sent successfully to {to}"

@tool
def create_file(filename: str, content: str) -> str:
    """Create a file with given content"""
    # Abstract implementation - replace with actual file operations
    print(f"[ACTION] Creating file: {filename}")
    print(f"[ACTION] Content length: {len(content)} characters")
    
    # This is where you'd implement:
    # - File system operations
    # - Path validation
    # - Permission checks
    # - Error handling for file creation
    
    # For now, just simulate the action
    return f"File '{filename}' created successfully"

def chat_with_lcel():
    """Main chat function using LCEL approach"""
    print("LangChain LCEL + Gemini Tool Calling Demo")
    print("\n🔍 Query Tools (return data):")
    print("  - get_weather: Get weather information")
    print("  - calculate: Perform mathematical calculations")
    print("\n⚡ Action Tools (perform operations):")
    print("  - add_row: Insert data into database")
    print("  - send_email: Send email notifications") 
    print("  - create_file: Create files with content")
    print("\nType 'quit' to exit\n")
    
    # Initialize Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0,
        convert_system_message_to_human=True
    )
    
    # Define all available tools
    tools = [get_weather, calculate, add_row, send_email, create_file]
    
    # Create custom prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant with access to two types of tools:

QUERY TOOLS (return data to include in your response):
- get_weather: Returns weather information
- calculate: Returns calculation results

ACTION TOOLS (perform operations, return confirmations):
- add_row: Inserts data into database tables
- send_email: Sends email notifications
- create_file: Creates files with content

For query tools, include the returned data in your response.
For action tools, acknowledge that the action was completed successfully."""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ])
    
    # Create LCEL agent
    agent = create_openai_functions_agent(llm, tools, prompt)
    
    # Create agent executor with memory
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,  # Set to False to reduce debug output
        memory=ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
    )
    
    # Main chat loop
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() == 'quit':
            print("Goodbye!")
            break
            
        try:
            response = agent_executor.invoke({"input": user_input})
            print(f"Assistant: {response['output']}\n")
            
        except Exception as e:
            print(f"Error: {str(e)}")
            print("Make sure to set your Google API key!")

if __name__ == "__main__":
    chat_with_lcel()
