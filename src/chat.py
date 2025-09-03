#!/usr/bin/env python3
# src/chat.py
# Script para a interface de linha de comando (CLI)

import sys
from search import initialize_models, connect_to_vectorstore, search_and_answer

def main():
    print("Iniciando sistema de perguntas e respostas sobre o documento...")
    
    try:
        # Inicializar modelos e conectar ao banco de dados
        embedding_model, llm = initialize_models()
        vectorstore = connect_to_vectorstore(embedding_model)
        print("Conectado ao banco de dados com sucesso!")
    except Exception as e:
        print(f"Erro ao inicializar: {e}")
        sys.exit(1)
    
    # Criar o loop de interação (CLI)
    print("\n=== Sistema de Perguntas e Respostas sobre o Documento ===")
    print("Digite 'sair' para encerrar o programa\n")
    
    while True:
        # Obter pergunta do usuário
        user_question = input("\nFaça sua pergunta: ")
        
        # Verificar se o usuário quer sair
        if user_question.lower() in ['sair', 'exit', 'quit']:
            print("Encerrando o programa. Até logo!")
            break
        
        # Buscar e responder à pergunta do usuário
        try:
            response = search_and_answer(user_question, vectorstore, llm)
            print(f"\nRESPOSTA: {response}")
        except Exception as e:
            print(f"Erro ao processar pergunta: {e}")

if __name__ == "__main__":
    main()
