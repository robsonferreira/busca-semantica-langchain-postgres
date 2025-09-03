#!/usr/bin/env python3
# src/search.py
# Módulo para buscar informações em documentos usando similaridade de vetores

import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain.prompts import PromptTemplate

# Carregar variáveis de ambiente do arquivo .env
load_dotenv()

# Verificar a variável de ambiente do Google
for k in ("GOOGLE_API_KEY", "PGVECTOR_URL","PGVECTOR_COLLECTION"):
    if not os.getenv(k):
        raise RuntimeError(f"Environment variable {k} is not set")

# Inicializar conexão com o banco de dados e modelos
def initialize_models():

    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.1
    )
    
    return embedding_model, llm

def connect_to_vectorstore(embedding_model):

    try:
        vectorstore = PGVector(
            embeddings=embedding_model,
            collection_name=os.getenv("PGVECTOR_COLLECTION"),
            connection=os.getenv("PGVECTOR_URL"),
            use_jsonb=True,
        )
        return vectorstore
    except Exception as e:
        raise RuntimeError(f"Erro ao conectar ao banco de dados: {e}")

def get_prompt_template():
    """
    Retorna o template de prompt para consulta
    
    Returns:
        PromptTemplate: Template formatado para consulta
    """
    prompt_template = """
    CONTEXTO:
    {context}

    REGRAS:
    - Responda somente com base no CONTEXTO.
    - Se a informação não estiver explicitamente no CONTEXTO, responda: "Não tenho informações necessárias para responder sua pergunta."
    - Nunca invente ou use conhecimento externo.
    - Nunca produza opiniões ou interpretações além do que está escrito.

    EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
    Pergunta: "Qual é a capital da França?"
    Resposta: "Não tenho informações necessárias para responder sua pergunta."

    Pergunta: "Quantos clientes temos em 2024?"
    Resposta: "Não tenho informações necessárias para responder sua pergunta."

    Pergunta: "Você acha isso bom ou ruim?"
    Resposta: "Não tenho informações necessárias para responder sua pergunta."

    PERGUNTA DO USUÁRIO:
    {user_question}

    RESPONDA A "PERGUNTA DO USUÁRIO"
    """
    
    return PromptTemplate(
        template=prompt_template,
        input_variables=["context", "user_question"]
    )

def search_and_answer(user_question, vectorstore, llm):

    try:
        # Buscar documentos relevantes
        results = vectorstore.similarity_search_with_score(user_question, k=10)
        
        # Extrair o contexto dos documentos recuperados
        context_text = ""
        for doc, score in results:
            context_text += doc.page_content + "\n\n"
        
        # Preparar o prompt com o contexto e a pergunta
        prompt = get_prompt_template()
        formatted_prompt = prompt.format(
            context=context_text,
            user_question=user_question
        )
        
        # Gerar resposta usando o LLM
        response = llm.invoke(formatted_prompt)
        return response.content
        
    except Exception as e:
        raise RuntimeError(f"Erro ao realizar busca ou gerar resposta: {e}")
