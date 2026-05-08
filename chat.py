import os
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

load_dotenv()

def chat_loop(vectorstore):
    llm = ChatGroq(
        model="llama3-8b-8192",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
    )

    print("💬 Chat with your documents. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        result = chain.invoke({"question": question})
        answer = result["answer"]
        sources = result.get("source_documents", [])

        print(f"\n🤖 AI: {answer}\n")

        if sources:
            print("📄 Sources:")
            seen = set()
            for doc in sources:
                src = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "")
                label = f"  - {src}" + (f", page {page+1}" if page != "" else "")
                if label not in seen:
                    print(label)
                    seen.add(label)
        print()