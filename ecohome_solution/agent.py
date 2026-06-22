"""
EcoHome Energy Advisor Agent
Built with LangGraph for intelligent energy optimization recommendations.
"""

import os
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import get_all_tools


# =============================================
# Agent State Schema
# =============================================

class AgentState(TypedDict):
    """State schema for the EcoHome Energy Advisor graph."""
    messages: Annotated[list[BaseMessage], add_messages]
    next_step: str


# =============================================
# Agent Class
# =============================================

class Agent:
    """
    EcoHome Energy Advisor Agent.

    Uses LangGraph to orchestrate tool calls and provide personalized
    energy optimization recommendations.

    Contract:
        - Constructor accepts at least `instructions` and `model`.
        - `invoke` method accepts at least `question` and `context`.
    """

    def __init__(
        self,
        instructions: str = "",
        model: str = "gpt-4o",
        temperature: float = 0.1,
    ):
        """
        Initialize the Energy Advisor agent.

        Args:
            instructions: System prompt/instructions for the agent.
            model: OpenAI model name to use.
            temperature: LLM temperature for response generation.
        """
        self.instructions = instructions
        self.model_name = model
        self.temperature = temperature

        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
        )

        # Initialize tools
        self.tools = get_all_tools()
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", ToolNode(self.tools))

        # Set entry point
        workflow.set_entry_point("agent")

        # Add conditional edges: agent decides whether to call tools or finish
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "tools": "tools",
                "end": END,
            },
        )

        # Tools always route back to agent
        workflow.add_edge("tools", "agent")

        return workflow.compile()

    def _agent_node(self, state: AgentState) -> dict:
        """
        Agent node: processes messages and decides next action.
        Injects system instructions and invokes the LLM with tools.
        """
        messages = state["messages"]

        # Inject system prompt if not already present
        if not messages or not isinstance(messages[0], SystemMessage):
            system_msg = SystemMessage(content=self.instructions)
            messages = [system_msg] + messages

        response = self.llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def _should_continue(self, state: AgentState) -> str:
        """Determine whether to continue with tools or end."""
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "end"

    def invoke(self, question: str, context: str = "") -> dict:
        """
        Process an energy optimization question.

        Args:
            question: The user's energy question.
            context: Additional context (e.g., time of day, preferences).

        Returns:
            Dictionary with 'response' (str) and 'messages' (list).
        """
        user_content = question
        if context:
            user_content = f"Context: {context}\n\nQuestion: {question}"

        initial_state = {
            "messages": [
                SystemMessage(content=self.instructions),
                HumanMessage(content=user_content),
            ],
            "next_step": "agent",
        }

        try:
            result = self.graph.invoke(initial_state)

            # Extract the final AI response
            final_response = ""
            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                    final_response = msg.content
                    break

            return {
                "response": final_response,
                "messages": result["messages"],
            }
        except Exception as e:
            error_msg = f"Error processing query: {str(e)}"
            return {
                "response": error_msg,
                "messages": [HumanMessage(content=question), AIMessage(content=error_msg)],
            }
