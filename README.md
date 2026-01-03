# 🤖 Chat PyGemini — Chat com Documentos usando RAG

Este projeto é um **chatbot inteligente baseado em RAG (Retrieval-Augmented Generation)** que permite conversar com seus próprios documentos PDF.  
Ele utiliza **Streamlit** para a interface, **LangChain** para orquestração, **Google Gemini** como LLM e **ChromaDB** como banco vetorial.

---

## 🚀 Funcionalidades

- 📄 Upload de múltiplos arquivos PDF
- ✂️ Quebra automática de documentos em *chunks*
- 🧠 Geração de embeddings com **Gemini Embeddings**
- 📦 Persistência do banco vetorial com **ChromaDB**
- 🔍 Recuperação de contexto relevante (RAG)
- 💬 Interface de chat interativa
- 🔁 Histórico de conversa mantido na sessão
- ⚙️ Seleção dinâmica do modelo Gemini

---

## 🧱 Arquitetura (RAG)
PDF → Text Splitter → Embeddings → ChromaDB
↓
Usuário → Pergunta → Retriever → LLM (Gemini) → Resposta
---

## 🛠️ Tecnologias Utilizadas

- **Python 3.10+**
- **Streamlit**
- **LangChain**
- **Google Gemini (LLM + Embeddings)**
- **ChromaDB**
- **PyPDF**
- **python-decouple**

---

## 📂 Estrutura do Projeto

├── app.py # Aplicação Streamlit
├── db/ # Banco vetorial (ChromaDB)
├── .env # Variáveis de ambiente
├── requirements.txt # Dependências
└── README.md

---

## 🔑 Pré-requisitos

- Python 3.10 ou superior
- Conta Google com acesso à **API Gemini**
- Chave de API do Google configurada

---

## ⚙️ Configuração do Ambiente
### 1️⃣ Clone o repositório


```bash
git clone https://github.com/kelver-web/chat-pygemini.git
cd chat-pygemini
```

2️⃣ Crie e ative um ambiente virtual  

python -m venv venv  

source venv/bin/activate  # Linux / Mac  

venv\Scripts\activate     # Windows  

3️⃣ Instale as dependências  

pip install -r requirements.txt  

🔐 Variáveis de Ambiente

Crie um arquivo .env na raiz do projeto:

GOOGLE_API_KEY=your_google_api_key_here

▶️ Executando a Aplicação
streamlit run app.py

🧠 Como Funciona
📄 Upload de PDFs

Os arquivos são carregados via sidebar

Cada PDF é salvo temporariamente

O texto é dividido em chunks com overlap

Os chunks são vetorizados e armazenados no ChromaDB

🔍 Recuperação de Contexto

A pergunta do usuário é convertida em embedding

O retriever busca os chunks mais relevantes

O contexto é passado ao modelo Gemini

💬 Chat

Histórico mantido via st.session_state

Respostas formatadas em Markdown

Caso não exista resposta no contexto, o modelo informa

🤖 Modelos Gemini Disponíveis

gemini-3-pro-preview

gemini-3-preview

gemini-2.5-flash

gemini-2.5-flash-lite

gemini-2.5-pro

O modelo pode ser alterado diretamente na interface.

🗃️ Persistência do Banco Vetorial

O banco vetorial é salvo no diretório db/

Ao reiniciar a aplicação, os embeddings são reutilizados

Evita reprocessamento desnecessário dos documentos

📜 Licença

Este projeto é livre para uso educacional e experimental.

✨ Autor

Desenvolvido por Kelver Alves
💡 Projeto educacional focado em RAG, IA aplicada e LLMs
