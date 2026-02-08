from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

modelo = ChatOpenAI(
    model="google/gemma-3-1b",
    openai_api_key="local",
    openai_api_base="http://127.0.0.1:1234/v1",
    temperature=0.4
)

prompt_cidade = PromptTemplate(
    template="Sugira UMA cidade brasileira para quem gosta de {interesse}. Responda apenas com o nome.",
    input_variables=["interesse"]
)

prompt_restaurantes = PromptTemplate(
    template="Sugira 3 restaurantes populares entre moradores de {cidade}.",
    input_variables=["cidade"]
)

prompt_cultural = PromptTemplate(
    template="Sugira atividades e locais culturais em {cidade}.",
    input_variables=["cidade"]
)

cadeia_1 = prompt_cidade | modelo | StrOutputParser()

extrair_cidade = RunnableLambda(
    lambda texto: {"cidade": texto.strip().split("\n")[0]}
)

cadeia_2 = prompt_restaurantes | modelo | StrOutputParser()
cadeia_3 = prompt_cultural | modelo | StrOutputParser()

cadeia = cadeia_1 | extrair_cidade | cadeia_2 | cadeia_3

print(cadeia.invoke({"interesse": "praias"}))
