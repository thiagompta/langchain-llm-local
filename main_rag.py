from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings

# =========================
# LLM LOCAL (Gemma)
# =========================

modelo = ChatOpenAI(
    model="google/gemma-3-1b",
    openai_api_key="local",
    openai_api_base="http://127.0.0.1:1234/v1",
    temperature=0.3
)

# =========================
# EMBEDDINGS LOCAIS
# =========================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# DOCUMENTOS
# =========================

arquivos = [
    "documentos/GTB_standard_Nov23.pdf",
    "documentos/GTB_gold_Nov23.pdf",
    "documentos/GTB_platinum_Nov23.pdf"
]

documentos = sum(
    [PyPDFLoader(arquivo).load() for arquivo in arquivos],
    []
)

# =========================
# SPLIT
# =========================

pedacos = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
).split_documents(documentos)

# =========================
# VECTOR STORE (FAISS)
# =========================

dados_recuperados = FAISS.from_documents(
    pedacos,
    embeddings
).as_retriever(search_kwargs={"k": 2})

# =========================
# PROMPT RAG
# =========================

prompt_consulta_seguro = ChatPromptTemplate.from_messages(
    [
        ("system", "Responda usando exclusivamente o conteúdo fornecido no contexto."),
        ("human", "{query}\n\nContexto:\n{contexto}\n\nResposta:")
    ]
)

# =========================
# CHAIN
# =========================

cadeia = prompt_consulta_seguro | modelo | StrOutputParser()

# =========================
# FUNÇÃO DE RESPOSTA
# =========================

def responder(pergunta: str):
    trechos = dados_recuperados.invoke(pergunta)
    contexto = "\n\n".join(t.page_content for t in trechos)
    return cadeia.invoke(
        {"query": pergunta, "contexto": contexto}
    )

# =========================
# TESTE
# =========================

print(
    responder(
        "Como devo proceder caso tenha um item comprado roubado e caso eu tenha o cartão platinum"
    )
)
