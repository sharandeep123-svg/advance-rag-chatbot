
from src.config import retriever

from langchain_core.runnables import RunnableLambda

from src.chains import (
    contextualize_chain,
    document_answer_chain,
    intent_chain,
    history_answer_chain,
    general_chain
)


# Convert LangChain responses into normal text
def get_text(response):

    if hasattr(response, "content"):
        return str(response.content)

    return str(response)


# Identify the correct intent
def detect_intent(question, history):

    result = intent_chain.invoke({
        "input": question,
        "chat_history": history
    })

    intent = get_text(result).strip().upper()

    print("\nIntent Chain Output:", intent)

    # Handle responses containing additional explanation
    for possible_intent in ["DOCUMENT", "HISTORY", "GENERAL"]:

        if possible_intent in intent.split():
            return possible_intent

    print("Unknown intent. Using GENERAL route.")

    return "GENERAL"


# Retrieve documents and generate answers
def retrieve_documents(inputs):

    print("\n--- DOCUMENT RETRIEVAL STARTED ---")

    # Rewrite the question using conversation history
    standalone_question = contextualize_chain.invoke({
        "input": inputs["input"],
        "chat_history": inputs["chat_history"]
    })

    standalone_question = get_text(standalone_question).strip()

    print("\nRewritten Question:", standalone_question)

    # Retrieve relevant documents
    documents = retriever.invoke(standalone_question)

    print("\nRetrieved Documents:", len(documents))

    # Display retrieved document previews
    for index, doc in enumerate(documents):

        print(f"\nDocument {index + 1}:")
        print(doc.page_content[:200])

    # Combine document contents
    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    # Check whether documents were retrieved
    if not context.strip():

        print("\nNo relevant documents found.")

        return "I don't know based on the provided documents."

    # Generate an answer using retrieved context
    answer = document_answer_chain.invoke({
        "input": standalone_question,
        "context": context
    })

    print("\n--- DOCUMENT ANSWER GENERATED ---")

    return get_text(answer)


# Main intent-based routing function
def route_request(inputs):

    question = inputs["input"]

    history = inputs.get("chat_history", [])

    print("\n================================")
    print("User Question:", question)
    print("================================")

    # Identify user intent
    intent = detect_intent(question, history)

    print("\nDetected Intent:", intent)

    # Route 1: Document questions
    if intent == "DOCUMENT":

        print("\nRouting to DOCUMENT chain")

        return retrieve_documents(inputs)

    # Route 2: Conversation history questions
    elif intent == "HISTORY":

        print("\nRouting to HISTORY chain")

        answer = history_answer_chain.invoke({
            "input": question,
            "chat_history": history
        })

        return get_text(answer)

    # Route 3: General questions
    elif intent == "GENERAL":

        print("\nRouting to GENERAL chain")

        answer = general_chain.invoke({
            "input": question,
            "chat_history": history
        })

        return get_text(answer)

    else:

        return "Sorry, I could not understand your question."


# Create the main RAG chain
rag_chain = RunnableLambda(route_request)
