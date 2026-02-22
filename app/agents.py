"""Orchestrator, Retriever, and Summarizer agents."""
from typing import Any, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.vectorstores import Chroma

from config import LLM_MODEL, OPENAI_API_KEY, TOP_K_RETRIEVAL
from app.tools import email_summary, add_bibtex_citation, search_arxiv


def get_llm(temperature: float = 0) -> ChatOpenAI:
    """Create LLM instance."""
    return ChatOpenAI(model=LLM_MODEL, temperature=temperature, api_key=OPENAI_API_KEY)


# --- Retriever Agent ---
def create_retriever_agent(vectorstore: Chroma) -> "RetrieverAgent":
    """Factory for retriever agent."""
    return RetrieverAgent(vectorstore)


class RetrieverAgent:
    """RAG-based retriever that fetches relevant PDF chunks."""

    def __init__(self, vectorstore: Chroma):
        self.vectorstore = vectorstore

    def retrieve(self, query: str, k: int = TOP_K_RETRIEVAL) -> str:
        """Fetch relevant chunks from the PDF vector database."""
        docs = self.vectorstore.similarity_search(query, k=k)
        if not docs:
            return "No relevant documents found in the PDF database."
        return "\n\n---\n\n".join(d.page_content for d in docs)


# --- Summarizer Agent ---
class SummarizerAgent:
    """Synthesizes answers from retrieved context."""

    def __init__(self):
        self.llm = get_llm()

    def summarize(self, query: str, context: str) -> str:
        """Generate answer from query and retrieved context."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a research assistant. Answer the user's question based on the provided context from PDF documents. "
             "Cite the source when possible. If the context doesn't contain relevant information, say so."),
            ("human", "Context:\n{context}\n\nQuestion: {query}"),
        ])
        chain = prompt | self.llm
        response = chain.invoke({"context": context, "query": query})
        return response.content


# --- Orchestrator Agent ---
def create_tools(vectorstore: Chroma, smtp_config: Optional[dict] = None):
    """Create tools for the orchestrator."""
    retriever = RetrieverAgent(vectorstore)

    @tool
    def retrieve_from_pdf(query: str, k: int = TOP_K_RETRIEVAL) -> str:
        """Retrieve relevant text chunks from the PDF vector database. Use this when the user asks about content in their uploaded PDFs."""
        return retriever.retrieve(query, k=k)

    @tool
    def search_arxiv_papers(query: str, max_results: int = 5) -> str:
        """Search arXiv for related academic papers. Use when the user wants to find related papers or literature."""
        return search_arxiv(query, max_results=max_results)

    @tool
    def add_citation_to_bibtex(key: str, title: str, author: str, year: str, url: str = "", abstract: str = "") -> str:
        """Add a paper citation to the BibTeX references file. Use when the user wants to save a citation."""
        return add_bibtex_citation(key=key, title=title, author=author, year=year, url=url, abstract=abstract)

    @tool
    def send_summary_email(to_email: str, subject: str, summary: str) -> str:
        """Email a summary to the specified address. Use when the user wants to email the research summary."""
        return email_summary(to_email, subject, summary, smtp_config)

    return [retrieve_from_pdf, search_arxiv_papers, add_citation_to_bibtex, send_summary_email]


class OrchestratorAgent:
    """Decomposes queries and coordinates Retriever and Summarizer agents."""

    def __init__(
        self,
        vectorstore: Chroma,
        smtp_config: Optional[dict] = None,
        enable_tools: bool = True,
    ):
        self.vectorstore = vectorstore
        self.retriever = RetrieverAgent(vectorstore)
        self.summarizer = SummarizerAgent()
        self.smtp_config = smtp_config or {}
        self.enable_tools = enable_tools

        if enable_tools:
            tools = create_tools(vectorstore, smtp_config)
            llm = get_llm()
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are an agentic PDF research assistant. Decompose user queries and use tools. "
                 "When users ask about PDF content, retrieve from the database. When they want related papers, search arXiv. "
                 "You can add citations to BibTeX or email summaries when requested."),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])
            agent = create_tool_calling_agent(llm, tools, prompt)
            self.agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
        else:
            self.agent_executor = None

    def process(self, query: str, chat_history: Optional[list] = None) -> str:
        """Process user query: decompose, retrieve, summarize, optionally use tools."""
        if self.agent_executor and self.enable_tools:
            result = self.agent_executor.invoke({
                "input": query,
                "chat_history": chat_history or [],
            })
            return result.get("output", "I couldn't generate a response.")

        # Fallback: simple RAG flow
        context = self.retriever.retrieve(query)
        return self.summarizer.summarize(query, context)
