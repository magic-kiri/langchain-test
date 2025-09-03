# LangChain Tool Calling Guide

A comprehensive guide for implementing tool calling with LangChain and Google Gemini.

## 📋 Table of Contents

1. [Overview](#overview)
2. [Setup & Installation](#setup--installation)
3. [Understanding Tool Types](#understanding-tool-types)
4. [Code Architecture](#code-architecture)
5. [Implementation Details](#implementation-details)
6. [Usage Examples](#usage-examples)
7. [Best Practices](#best-practices)
8. [Troubleshooting](#troubleshooting)

## Overview

Tool calling allows Large Language Models (LLMs) to interact with external systems and perform actions beyond text generation. This implementation uses:

- **LangChain** - Framework for building LLM applications
- **Google Gemini** - LLM with tool calling capabilities
- **LCEL (LangChain Expression Language)** - Modern, composable approach

## Setup & Installation

### Prerequisites
- Python 3.8+
- Google AI Studio API key

### Installation
```bash
pip install langchain langchain-google-genai
```

### API Key Setup
1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create a new API key
3. Replace `"your-google-api-key-here"` in the code

## Understanding Tool Types

### 🔍 Query Tools (Data Retrieval)
Tools that **fetch information** and return data for the LLM to include in responses.

**Characteristics:**
- Return meaningful data
- Used to enhance LLM knowledge
- Examples: weather APIs, calculations, database queries

**Example:**
```python
@tool
def get_weather(city: str) -> str:
    """Get current weather for a city"""
    # API call logic here
    return "72°F, sunny"
```

### ⚡ Action Tools (Side Effects)
Tools that **perform operations** and return confirmation messages only.

**Characteristics:**
- Execute actions/operations
- Return status/confirmation messages
- Examples: database inserts, sending emails, file creation

**Example:**
```python
@tool
def send_email(to: str, subject: str) -> str:
    """Send an email"""
    # Email sending logic here
    return "Email sent successfully"
```

## Code Architecture

### Core Components

```python
# 1. LLM Initialization
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0,
    convert_system_message_to_human=True  # Gemini-specific
)

# 2. Tool Definition
@tool
def my_tool(param: str) -> str:
    """Tool description"""
    return "result"

# 3. Agent Creation (LCEL)
agent = create_openai_functions_agent(llm, tools, prompt)

# 4. Execution
agent_executor = AgentExecutor(agent=agent, tools=tools)
```

### LCEL vs Classic Approach

| Feature | Classic Agent | LCEL Agent (✓ Used) |
|---------|---------------|----------------------|
| Setup | Simple one-liner | More explicit setup |
| Customization | Limited | Highly customizable |
| Performance | Good | Better (optimized) |
| Future Support | Deprecated | Actively developed |

## Implementation Details

### 1. Tool Definition Pattern

```python
@tool
def tool_name(param1: type, param2: type = default) -> str:
    """
    Clear description of what the tool does.
    
    Args:
        param1: Description of parameter
        param2: Description with default value
    
    Returns:
        String description of result/confirmation
    """
    # Implementation logic
    print(f"[ACTION/API CALL] Debug message")
    
    # For Query Tools: return actual data
    # For Action Tools: return confirmation message
    return "Result or confirmation message"
```

### 2. Prompt Template Structure

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "System instructions explaining tool types"),
    MessagesPlaceholder(variable_name="chat_history"),  # Memory
    ("human", "{input}"),                               # User input
    MessagesPlaceholder(variable_name="agent_scratchpad") # Tool results
])
```

### 3. Memory Integration

```python
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)
```

## Usage Examples

### Query Tool Example
```
User: "What's the weather in Tokyo?"

Flow:
1. LLM identifies need for weather data
2. Calls get_weather("Tokyo")
3. Tool returns: "78°F, rainy and humid"
4. LLM includes data in response: "The weather in Tokyo is currently 78°F, rainy and humid."
```

### Action Tool Example
```
User: "Send an email to john@example.com about the meeting"

Flow:
1. LLM identifies action needed
2. Calls send_email("john@example.com", "Meeting", "...")
3. Tool returns: "Email sent successfully"
4. LLM confirms: "I've sent the email to john@example.com about the meeting."
```

### Mixed Tool Usage
```
User: "Check weather in Paris and log it to weather_data table"

Flow:
1. LLM calls get_weather("Paris") → "68°F, partly cloudy"
2. LLM calls add_row("weather_data", "Paris: 68°F, partly cloudy") → "Row added"
3. LLM responds with both weather info and confirmation of logging
```

## Best Practices

### 1. Tool Design
- **Clear descriptions**: Essential for LLM to understand when to use tools
- **Type hints**: Help with parameter validation
- **Error handling**: Always return meaningful error messages
- **Logging**: Use print statements for debugging actions

### 2. Query Tools
```python
# ✅ Good - Returns actual data
def get_user(user_id: str) -> str:
    user_data = database.get_user(user_id)
    return f"User: {user_data.name}, Email: {user_data.email}"

# ❌ Bad - Returns generic message
def get_user(user_id: str) -> str:
    database.get_user(user_id)
    return "User retrieved"
```

### 3. Action Tools
```python
# ✅ Good - Returns confirmation
def delete_user(user_id: str) -> str:
    database.delete_user(user_id)
    return f"User {user_id} deleted successfully"

# ❌ Bad - Returns actual data instead of confirmation
def delete_user(user_id: str) -> str:
    user_data = database.delete_user(user_id)
    return f"Deleted user: {user_data}"
```

### 4. Error Handling
```python
@tool
def safe_tool(param: str) -> str:
    """Tool with proper error handling"""
    try:
        # Tool logic here
        result = some_operation(param)
        return f"Success: {result}"
    except Exception as e:
        return f"Error: {str(e)}"
```

## Troubleshooting

### Common Issues

#### 1. API Key Errors
```
Error: API key not found
```
**Solution:** Ensure `GOOGLE_API_KEY` environment variable is set correctly.

#### 2. Tool Not Called
```
LLM responds without using available tools
```
**Solutions:**
- Improve tool description
- Make user request more explicit
- Check if tool parameters match expected types

#### 3. Memory Issues
```
Agent doesn't remember previous conversation
```
**Solution:** Ensure `ConversationBufferMemory` is properly configured in `AgentExecutor`.

#### 4. Verbose Output
```
Too much debug information
```
**Solution:** Set `verbose=False` in `AgentExecutor`.

### Debugging Tips

1. **Enable verbose mode** to see tool calling process
2. **Add print statements** in tool functions to trace execution
3. **Check tool descriptions** - they guide LLM's decision making
4. **Test tools individually** before integrating with agent

## Running the Code

1. **Install dependencies:**
   ```bash
   pip install langchain langchain-google-genai
   ```

2. **Set API key:**
   ```python
   os.environ["GOOGLE_API_KEY"] = "your-actual-api-key"
   ```

3. **Run the script:**
   ```bash
   python tool_calling_demo.py
   ```

4. **Try example queries:**
   - "What's the weather in Mumbai?"
   - "Calculate 25 * 17 + 8"
   - "Add user 'Alice Smith' to users table"
   - "Send email to team@company.com about project update"
   - "Create a file called report.txt with today's summary"

## Next Steps

- **Implement real business logic** in abstract action tools
- **Add error handling and validation** for production use
- **Integrate with actual APIs** (weather, email services, databases)
- **Add more sophisticated tools** based on your use case
- **Implement streaming responses** for better user experience

---

**Note:** This implementation uses abstract action tools. Replace the `print()` statements and mock implementations with your actual business logic (database operations, API calls, etc.).