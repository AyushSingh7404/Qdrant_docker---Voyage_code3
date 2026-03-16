mkdir qdrant_data

docker run -p 6333:6333 -v "%cd%\qdrant_data:/qdrant/storage" qdrant/qdrant

pip install qdrant-client

pip install voyageai

set VOYAGE_API_KEY=your-api-key-here