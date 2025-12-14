import streamlit as st 
from dotenv import load_dotenv 
import os 
from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from openai import OpenAI
from types import SimpleNamespace
from htmlTemplates import css, bot_template, user_template

def get_pdf_text(pdf_docs):
    text  = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for  page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunk(raw_text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200 ,
        length_function=len
    )
    chunk = text_splitter.split_text(raw_text)
    return chunk
    
def get_vectorestore(text_chunk): 
    embeddings_function = OpenAIEmbeddings(model="text-embedding-3-small")
    
    vectorestore = FAISS.from_texts(
        texts= text_chunk ,
        embedding= embeddings_function
    )
    return vectorestore
    
# def get_conversation_chain(vectorestore):
#     llm = ChatOpenAI()
#     memory = ConversationBufferMemory(memory_key='chat_history' ,return_messages= True)
#     conversation_chain = ConversationalRetrievalChain.from_llm(
#         llm= llm ,retriever= vectorestore.as_retriever() ,
#         memory =memory
#     )
    
#     return conversation_chain

def get_conversation_chain(vectorstore):
    # Build a minimal conversation object that holds the vectorstore
    # and a simple in-memory chat history. We'll call OpenAI directly
    # for responses using retrieved documents as context.
    conversation = {
        "vectorstore": vectorstore,
        "chat_history": []  # list of SimpleNamespace(content=...)
    }
    return conversation

def handle_userinput(user_question):
    if st.session_state.conversation is None:
        st.error("Please upload and process PDFs first!")
        return
        
    conv = st.session_state.conversation
    vectorstore = conv['vectorstore']

    # Retrieve top documents
    try:
        docs = vectorstore.similarity_search(user_question, k=4)
    except Exception:
        retriever = getattr(vectorstore, 'as_retriever', lambda: None)()
        docs = retriever.get_relevant_documents(user_question) if retriever else []

    context = "\n---\n".join([d.page_content for d in docs]) if docs else ""

    system_prompt = (
        "You are a helpful assistant. Use the provided document context to answer the question."
    )

    messages = []
    messages.append({"role": "system", "content": system_prompt})
    # include recent chat history
    for idx, msg in enumerate(conv['chat_history']):
        role = getattr(msg, 'role', None)
        if role is None:
            role = 'user' if idx % 2 == 0 else 'assistant'
        messages.append({"role": role, "content": msg.content})

    user_message = f"Context:\n{context}\n\nQuestion: {user_question}"
    messages.append({"role": "user", "content": user_message})

    openai_api_key = os.getenv('OPENAI_API_KEY')
    if not openai_api_key:
        st.error("OPENAI_API_KEY not set in environment")
        return

    client = OpenAI(api_key=openai_api_key)
    try:
        resp = client.chat.completions.create(
            model=os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo'),
            messages=messages,
            temperature=0.2,
            max_tokens=512,
        )
        answer = resp.choices[0].message.content.strip()
    except Exception as e:
        st.error(f"OpenAI request failed: {e}")
        return

    # Save to conversation history and mirror to session_state for UI
    conv['chat_history'].append(SimpleNamespace(content=user_question))
    conv['chat_history'].append(SimpleNamespace(content=answer))
    st.session_state.chat_history = conv['chat_history']

    for i, message in enumerate(st.session_state.chat_history):
        if i % 2 == 0:
            st.write(user_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
        else:
            st.write(bot_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)




def main():
    load_dotenv()
    
    st.set_page_config(
        page_title= "Chat With MUltiple PDF" ,
        page_icon= ":books:"
    )
    
    st.write(css ,unsafe_allow_html=True)
    
    if 'conversation' not in st.session_state:
        st.session_state.conversation = None 
        
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = None
        
        
    st.header("Chat With MUltiple PDF :books:")
    user_question =  st.text_input('Ask Question From PDF') 
    
    if user_question:
        handle_userinput(user_question)
    
    # st.write(user_template.replace("{{MSG}}" ,"Hello AI") ,unsafe_allow_html=True)
    # st.write(bot_template.replace("{{MSG}}" ,"Hello Human") ,unsafe_allow_html=True)
    
    with st.sidebar:
        st.subheader("Your Documents")
        pdf_docs = st.file_uploader(
            "Upload Your PDFs here and click on Process" ,accept_multiple_files=True)
       
        if st.button("Process"):
            with st.spinner('Processing'):
                #get pdf text 
                raw_text = get_pdf_text(pdf_docs)
                
                #get text chunk 
                text_chunk = get_text_chunk(raw_text) 
                  
                #create vectore store
                vectorestore = get_vectorestore(text_chunk)
                
                #create conversation chain
                st.session_state.conversation = get_conversation_chain(vectorestore)
                
    # st.session_state.conversation       
               

    



if __name__ == "__main__":
    main() 


# import streamlit as st
# from dotenv import load_dotenv
# from PyPDF2 import PdfReader
# from langchain.text_splitter import CharacterTextSplitter
# from langchain.embeddings import OpenAIEmbeddings, HuggingFaceInstructEmbeddings
# from langchain.vectorstores import FAISS
# from langchain.chat_models import ChatOpenAI
# from langchain.memory import ConversationBufferMemory
# from langchain.chains import ConversationalRetrievalChain
# from htmlTemplates import css, bot_template, user_template
# from langchain.llms import HuggingFaceHub

# def get_pdf_text(pdf_docs):
#     text = ""
#     for pdf in pdf_docs:
#         pdf_reader = PdfReader(pdf)
#         for page in pdf_reader.pages:
#             text += page.extract_text()
#     return text


# def get_text_chunks(text):
#     text_splitter = CharacterTextSplitter(
#         separator="\n",
#         chunk_size=1000,
#         chunk_overlap=200,
#         length_function=len
#     )
#     chunks = text_splitter.split_text(text)
#     return chunks


# def get_vectorstore(text_chunks):
#     embeddings = OpenAIEmbeddings()
#     # embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
#     vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
#     return vectorstore


# def get_conversation_chain(vectorstore):
#     llm = ChatOpenAI()
#     # llm = HuggingFaceHub(repo_id="google/flan-t5-xxl", model_kwargs={"temperature":0.5, "max_length":512})

#     memory = ConversationBufferMemory(
#         memory_key='chat_history', return_messages=True)
#     conversation_chain = ConversationalRetrievalChain.from_llm(
#         llm=llm,
#         retriever=vectorstore.as_retriever(),
#         memory=memory
#     )
#     return conversation_chain


# def handle_userinput(user_question):
#     response = st.session_state.conversation({'question': user_question})
#     st.session_state.chat_history = response['chat_history']

#     for i, message in enumerate(st.session_state.chat_history):
#         if i % 2 == 0:
#             st.write(user_template.replace(
#                 "{{MSG}}", message.content), unsafe_allow_html=True)
#         else:
#             st.write(bot_template.replace(
#                 "{{MSG}}", message.content), unsafe_allow_html=True)


# def main():
#     load_dotenv()
#     st.set_page_config(page_title="Chat with multiple PDFs",
#                        page_icon=":books:")
#     st.write(css, unsafe_allow_html=True)

#     if "conversation" not in st.session_state:
#         st.session_state.conversation = None
#     if "chat_history" not in st.session_state:
#         st.session_state.chat_history = None

#     st.header("Chat with multiple PDFs :books:")
#     user_question = st.text_input("Ask a question about your documents:")
#     if user_question:
#         handle_userinput(user_question)

#     with st.sidebar:
#         st.subheader("Your documents")
#         pdf_docs = st.file_uploader(
#             "Upload your PDFs here and click on 'Process'", accept_multiple_files=True)
#         if st.button("Process"):
#             with st.spinner("Processing"):
#                 # get pdf text
#                 raw_text = get_pdf_text(pdf_docs)

#                 # get the text chunks
#                 text_chunks = get_text_chunks(raw_text)

#                 # create vector store
#                 vectorstore = get_vectorstore(text_chunks)

#                 # create conversation chain
#                 st.session_state.conversation = get_conversation_chain(
#                     vectorstore)


# if __name__ == '__main__':
#     main()