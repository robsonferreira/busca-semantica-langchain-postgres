#!/usr/bin/env python3
# src/ingest.py
# Script para ler, processar e armazenar múltiplos PDFs em um banco de dados vetorial
import os
import glob
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Importar a classe de embeddings do Google
from langchain_google_genai import GoogleGenerativeAIEmbeddings 
from langchain_core.documents import Document
from langchain_postgres import PGVector

# Carregar variáveis de ambiente do arquivo .env
load_dotenv()

# Verificar a variável de ambiente do Google
for k in ("GOOGLE_API_KEY", "PGVECTOR_URL","PGVECTOR_COLLECTION"):
    if not os.getenv(k):
        raise RuntimeError(f"Environment variable {k} is not set")

def process_pdf(pdf_path, embedding_model, db, id_prefix):
    """
    Processa um único arquivo PDF e armazena no banco de dados vetorial.
    
    Args:
        pdf_path (Path): Caminho para o arquivo PDF
        embedding_model: Modelo de embeddings a ser usado
        db: Conexão com o banco de dados vetorial
        id_prefix (str): Prefixo para os IDs dos documentos
        
    Returns:
        int: Número de chunks processados ou 0 em caso de erro
    """
    try:
        print(f"Processando arquivo: {pdf_path.name}")
        
        # Passo 1: Carregar o documento PDF
        documents = PyPDFLoader(str(pdf_path)).load()
        print(f"  Arquivo carregado com sucesso! Total de páginas: {len(documents)}")
        
        # Passo 2: Dividir o documento em chunks
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=150, 
            add_start_index=False
        ).split_documents(documents)
        
        if not chunks:
            print(f"  Aviso: Nenhum chunk gerado para {pdf_path.name}")
            return 0
            
        print(f"  Documento dividido em {len(chunks)} chunks")
        
        # Passo 3: Enriquecer os documentos
        enriched = [
            Document(
                page_content=d.page_content.replace('\x00', ''),
                metadata={
                    **{k: v for k, v in d.metadata.items() if v not in ("", None)},
                    "source_file": pdf_path.name,  # Adicionar nome do arquivo à metadata
                }
            )
            for d in chunks
        ]
        
        # Passo 4: Gerar IDs únicos para este arquivo
        ids = [f"{id_prefix}-{i}" for i in range(len(enriched))]
        
        # Passo 5: Ingerir os documentos no banco de dados
        db.add_documents(documents=enriched, ids=ids)
        print(f"  Ingestão concluída para {pdf_path.name}")
        
        return len(chunks)
    except Exception as e:
        print(f"  Erro ao processar {pdf_path.name}: {e}")
        return 0

def main():
    print("Iniciando processo de ingestão de documentos PDF...")
    
    # Passo 1: Inicializar o modelo de embeddings
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )
    
    # Passo 2: Conectar ao banco de dados vetorial
    try:
        db = PGVector(
            embeddings=embedding_model,
            collection_name=os.getenv("PGVECTOR_COLLECTION"),
            connection=os.getenv("PGVECTOR_URL"),
            use_jsonb=True,
        )
    except Exception as e:
        print(f"Erro ao conectar ao banco de dados: {e}")
        return

    # Passo 3: Encontrar todos os arquivos PDF na pasta documents/ na raiz do projeto
    current_dir = Path(__file__).parent.parent / "documents"
    pdf_files = list(current_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("Nenhum arquivo PDF encontrado na pasta documents/.")
        return
    
    print(f"Encontrados {len(pdf_files)} arquivos PDF para processar.")
    
    # Passo 4: Processar cada arquivo PDF
    total_chunks = 0
    processed_files = 0
    
    for i, pdf_path in enumerate(pdf_files):
        # Usar o índice como parte do prefixo para garantir IDs únicos entre arquivos
        chunks_count = process_pdf(pdf_path, embedding_model, db, f"doc-{i}")
        
        if chunks_count > 0:
            total_chunks += chunks_count
            processed_files += 1
    
    # Passo 5: Mostrar resumo da operação
    print("\nResumo da ingestão:")
    print(f"  Arquivos processados: {processed_files}/{len(pdf_files)}")
    print(f"  Total de chunks inseridos: {total_chunks}")
    print(f"  Coleção utilizada: '{os.getenv('PGVECTOR_COLLECTION')}'")
    
    if processed_files == len(pdf_files):
        print("Todos os arquivos foram processados com sucesso!")
    else:
        print(f"Aviso: {len(pdf_files) - processed_files} arquivos não puderam ser processados completamente.")

if __name__ == "__main__":
    main()
