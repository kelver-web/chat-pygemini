import streamlit as st
import os
import tempfile # para criar um arquivo temporário, nativo do python

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain # Para combinar os chunks, se houver mais de um
from langchain_classic.chains.retrieval import create_retrieval_chain # Para pesquisar no vetor store, se houver mais de um
from langchain_chroma import Chroma

from decouple import config


os.environ["GOOGLE_API_KEY"] = config("GOOGLE_API_KEY")

embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001") # Modelo de vetorização do Google Gemini, existe outros.

persist_directory = "db"

# Função para processar PDFs, ela retorna os chunks do documento, que serão usados para alimentar o modelo
def process_pdf(file):
    # O arquivo precisa ser salvo temporariamente para que o PyPDFLoader consiga ler, então usamos a biblioteca tempfile,
    # Passamos o delete=False para que o arquivo não seja deletado automaticamente ao fechar o contexto
    # E passamos o sufixo .pdf para que o PyPDFLoader reconheça o formato
    # O nome do arquivo é gerado automaticamente
    # Salvamos o caminho do arquivo temporário na variável temp_file_path para usar depois.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file.read())
        temp_file_path = tmp_file.name
        
    loader = PyPDFLoader(temp_file_path)
    docs = loader.load() # Carrega o documento PDF, retornando uma lista de Documentos do LangChain
    
    # Remove o arquivo temporário após o carregamento, para evitar acúmulo de arquivos
    os.remove(temp_file_path)
    
    # Faz o split dos chunks, para facilitar o processamento pelo modelo
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400,
    )
    # Divide o documento em pedaços menores
    chunks = text_splitter.split_documents(documents=docs)
    return chunks


# Função para carregar o vetor store existente, se houver, para evitar recriar toda vez, evitando o carregamento desnecessário, e retornar o vetor store
def load_existing_vector_store():
    # Verifica se o diretorio existe, se existir, carrega o vetor store, senão retorna None
    if os.path.exists(os.path.join(persist_directory)):
        vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding # Aqui você pode passar a função de embedding que estiver usando
        )
        return vector_store
    return None

# Função para adicionar novos documentos ao vetor store existente, ou criar um novo se não houver, e retornar o vetor store atualizado.
def add_to_vector_store(chunks, vector_store=None):
    if vector_store:
        vector_store.add_documents(chunks)
    else:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding, # Aqui você pode passar a função de embedding que estiver usando
            persist_directory=persist_directory,
        )
    return vector_store


# Função para perguntar ao modelo, retornando a resposta
def ask_question(model, query, vector_store):
    llm = ChatGoogleGenerativeAI(model=model)
    retriever = vector_store.as_retriever()
    
    system_prompt ="""
        Use o contexto fornecido para responder à pergunta do usuário.
        se não encontrar uma resposta no contexto, explique não há informação disponível.
        Responda em formato de markdown e com visualiações eleboradas e iterativas.
        Contexto: {context}
    """
    
    messages = [("system", system_prompt)]
    

    for message in st.session_state.messages: # Vai buscar no session state do streamlit as mensagens
        messages.append((message.get('role'), message.get('content')))
    messages.append(("human", '{input}'))
    
    # Cria o prompt
    prompt = ChatPromptTemplate.from_messages(messages)
    
    # Cria o chain
    combine_chain = create_stuff_documents_chain(
        llm=llm,
        prompt= prompt,
    )
    
    # Cria o chain, combinando o prompt e o chain
    chain = create_retrieval_chain(retriever, combine_chain)
    
    response = chain.invoke({"input": query})
    
    return response.get('answer')
    
    
vector_store = load_existing_vector_store()


st.set_page_config(
    page_title="Chat PyGemini",
    page_icon="📄",
)

st.title("🤖 Chat com seus documentos (RAG)")

with st.sidebar:
    st.header('📄 Upload de Arquivos')
    uploaded_files = st.file_uploader(
        label="Carregue seus documentos aqui",
        type=['pdf'],
        accept_multiple_files=True
    )
    # Se houver arquivos carregados, processa cada um deles, extraindo os chunks, e os armazena em uma lista
    if uploaded_files:
        with st.spinner('Processando documentos...'):
            all_chunks = []
            for uploaded_file in uploaded_files:
                chunks = process_pdf(file=uploaded_file)
                all_chunks.extend(chunks)
            vector_store = add_to_vector_store(
                chunks=all_chunks,
                vector_store=vector_store,
            )

    models_options = [
        'gemini-3-pro-preview',
        "gemini-3-preview",
        "gemini-2.5-flash",
        'gemini-2.5-flash-lite',
        'gemini-2.5-pro',
    ]
    selected_model = st.sidebar.selectbox(
        label="Selecione o modelo Gemini",
        options=models_options,
    )

# Se nao houver a chave 'messages' no session state, cria uma
if 'messages' not in st.session_state:
    st.session_state['messages'] = []

question = st.chat_input("Como posso ajudar você hoje?")

# Se houver uma pergunta e um vetor store, ou seja, uma pergunta e um vetor store, chama a funcao ask_question
if vector_store and question:
    
    for message in st.session_state.messages:
        st.chat_message(message.get('role')).write(message.get('content'))
    
    st.chat_message('user').write(question)
    st.session_state.messages.append({'role': 'user', 'content': question})
    
    with st.spinner('Gerando resposta...'):
        response = ask_question(
            model=selected_model,
            query=question,
            vector_store=vector_store,
        )
        
        st.chat_message('ai').write(response)
        st.session_state.messages.append({'role': 'ai', 'content': response})
