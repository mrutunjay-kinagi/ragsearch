"""
Utility functions for the ragsearch package.
"""
import pandas as pd
import logging
from .embedding_models import extract_embeddings


def extract_textual_columns(data: pd.DataFrame) -> list:
    """
    Extract columns containing textual data from a DataFrame.
    """
    try:
        textual_columns = data.select_dtypes(include=['object']).columns.to_list()
        logging.info(f"Extracted textual columns: {textual_columns}")
        return textual_columns
    except Exception as e:
        logging.error(f"Failed to extract textual columns: {e}")
        raise

def extract_numeric_columns(data: pd.DataFrame) -> list:
    """
    Extract columns containing numeric data from a DataFrame.
    """
    try:
        numeric_columns = data.select_dtypes(include=['number']).columns.to_list()
        logging.info(f"Extracted numeric columns: {numeric_columns}")
        return numeric_columns
    except Exception as e:
        logging.error(f"Failed to extract numeric columns: {e}")
        raise

def preprocess_search_text(text: str) -> str:
    """
    Preprocess text by stripping whitespace and converting to lowercase.

    Args:
        text (str): The input text string.
    Returns:
        str: The preprocessed text string.
    """
    return text.strip().lower()

def preprocess_text(row, columns, numeric_columns=None):
    """
    Preprocess text data in the specified columns of a DataFrame row.

    Text columns are joined with ' | '. If numeric_columns are provided,
    they are formatted as 'col: value' pairs and joined.
    """
    parts = [str(row[col]) if pd.notna(row[col]) else "" for col in columns]
    if numeric_columns:
        for col in numeric_columns:
            if col not in columns and pd.notna(row[col]):
                val = row[col]
                if isinstance(val, float) and val.is_integer():
                    val = int(val)
                parts.append(f"{col}: {val}")
    return " | ".join(parts)


def batch_generate_embeddings(embedding_model, texts: list) -> list:
    """
    Generate embeddings for a batch of text data using the embedding model.
    """
    try:
        response = embedding_model.embed(texts=texts)
        embeddings = extract_embeddings(response)
        logging.info("Generated embeddings successfully.")
        return embeddings
    except Exception as e:
        logging.error(f"Failed to generate embeddings: {e}")
        raise

def insert_embeddings_to_vector_db(vector_db, data, metadata_columns):
    """
    Inserts embeddings and associated metadata into the vector database.

    Backends with an ``insert_many`` method (ChromaDB) get the whole batch
    at once, since one persistent-store write per record is slow; the
    FAISS backend keeps the per-record ``insert`` path.
    """
    try:
        # to_dict("records") and tolist() instead of iterrows(): building a
        # pandas Series per record was a measurable share of setup time on a
        # 10,000-record table, for the same dicts.
        embeddings = data["embedding"].tolist()
        metadatas = data[metadata_columns].to_dict("records")
        if hasattr(vector_db, "insert_many"):
            vector_db.insert_many(embeddings, metadatas)
        else:
            for embedding, metadata in zip(embeddings, metadatas):
                vector_db.insert(embedding=embedding, metadata=metadata)

        logging.info("Embeddings and metadata successfully stored in the vector database.")
    except Exception as e:
        logging.error(f"Failed to store embeddings in vector database: {e}")
        raise

def search_vector_db(vector_db, query_embedding: list, top_k: int = 5) -> list:
    """
    Search for the top-k most relevant results in the vector database for a given query embedding.
    """
    try:
        results = vector_db.search(query_embedding, top_k=top_k)
        logging.info(f"Search completed. Found {len(results)} results.")
        return results
    except Exception as e:
        logging.error(f"Failed to search in vector database: {e}")
        raise

def log_data_summary(data: pd.DataFrame):
    """
    Log a summary of the DataFrame, including its shape and data types.
    """
    logging.info(f"Data Summary:\nShape: {data.shape}\nData Types:\n{data.dtypes}")
