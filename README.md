# LangChain e Python – Criando Ferramentas com LLM Local

Este projeto foi desenvolvido com fins **acadêmicos** para explorar a construção de aplicações com **Large Language Models (LLMs)** utilizando **Python** e **LangChain**, com foco em **orquestração de prompts, cadeias (chains), validação de saídas e RAG (Retrieval-Augmented Generation)**.

Durante o desenvolvimento, o projeto foi **adaptado para utilizar uma LLM local**, garantindo **execução offline, custo zero e maior controle sobre o ambiente**, sem comprometer os conceitos centrais ensinados no curso.

---

## 📌 Objetivos do Projeto

- Explorar o uso do **LangChain** para orquestrar LLMs de forma modular
- Criar **pipelines declarativos** com prompts, modelos e parsers
- Implementar **cadeias sequenciais e multi-etapas**
- Trabalhar com **validação de saídas usando Pydantic**
- Construir um pipeline de **RAG** utilizando documentos PDF
- Adaptar o projeto para rodar com **LLM local**, mantendo compatibilidade conceitual

---

## 🔄 Adaptação para LLM Local

Originalmente, os exemplos do curso utilizam a **API da OpenAI** (ex: GPT-3.5 / GPT-4).  
Para fins acadêmicos, este projeto foi **adaptado para utilizar um modelo local**, especificamente:

- **Modelo:** `google/gemma-3-1b`
- **Execução:** servidor local compatível com a API OpenAI
- **Endpoint:** `http://127.0.0.1:1234/v1`

### 🎯 Por que usar uma LLM local?

- Execução **100% offline**
- **Custo zero**
- Maior **reprodutibilidade**
- Independência de chaves de API
- Ideal para **aprendizado e experimentação**

> ⚠️ Observação: modelos locais menores (como 1B) possuem limitações, especialmente em saídas JSON estritamente formatadas. Por isso, o projeto prioriza **saídas em texto livre** quando necessário.

---

## 🧠 Principais Mudanças em Relação à Versão com OpenAI

### 🔹 1. Substituição do modelo
```python
from langchain_openai import ChatOpenAI

modelo = ChatOpenAI(
    model="google/gemma-3-1b",
    openai_api_key="local",
    openai_api_base="http://127.0.0.1:1234/v1",
    temperature=0.3
)
🔹 2. Uso de Embeddings Locais

Em vez de OpenAIEmbeddings, foram utilizados embeddings locais:

from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


Isso garante que todo o pipeline de RAG seja executado localmente.

🔹 3. Ajustes em Output Parsers

StrOutputParser foi priorizado em etapas iniciais

Uso de JSON foi limitado a cenários controlados

Evita falhas comuns em modelos locais pequenos

🔹 4. Uso de RunnableLambda para Encadeamento

Para conectar corretamente a saída de uma cadeia como entrada da próxima, foi utilizado:

from langchain_core.runnables import RunnableLambda

extrair_cidade = RunnableLambda(
    lambda texto: {"cidade": texto.strip()}
)


Isso garante contratos claros de entrada e saída entre as cadeias.

📚 RAG – Retrieval-Augmented Generation

O projeto implementa RAG com os seguintes componentes:

Document Loaders: PyPDFLoader

Text Splitter: RecursiveCharacterTextSplitter

Vector Store: FAISS

Embeddings: Sentence Transformers (local)

Prompt contextualizado para respostas baseadas exclusivamente nos documentos

Fluxo simplificado:

PDFs → Split → Embeddings → FAISS → Retriever → Prompt + Contexto → LLM

🧪 Exemplo de Uso
print(
    responder(
        "Como devo proceder caso tenha um item comprado roubado e possua o cartão Platinum?"
    )
)


A resposta é gerada exclusivamente com base nos documentos fornecidos, sem uso de conhecimento externo do modelo.

⚠️ Limitações Conhecidas

Modelos locais pequenos podem:

Ignorar instruções de JSON rígido

Resumir excessivamente respostas

O foco do projeto é aprendizado e arquitetura, não produção

🎓 Contexto Acadêmico

Este projeto foi desenvolvido exclusivamente para fins acadêmicos, com ênfase em:

Entendimento de arquitetura de aplicações com LLMs

Boas práticas com LangChain

Modularidade e desacoplamento de modelos

Execução local e reprodutível

🚀 Tecnologias Utilizadas

Python

LangChain

LangGraph (conceitos)

FAISS

Sentence Transformers

Pydantic

LLM Local (Gemma)

📌 Conclusão

A adaptação para LLM local demonstra que os conceitos ensinados no curso são independentes do provedor de modelo, reforçando a flexibilidade do LangChain e a importância de arquiteturas bem definidas para aplicações de IA.