# ragsearch Samples

This folder contains example scripts to help new users get started with the ragsearch package.

## How to Use

1. **Install dependencies**
   - Make sure you have installed all dependencies using Poetry, including the chromadb extra for the ChromaDB samples:
     ```bash
     poetry install --extras chromadb
     ```

2. **Create a ChromaDB SQLite file (for ChromaDB samples)**

   - Run the provided script to generate a test database:
     ```bash
     poetry run python samples/create_chromadb.py
     ```

3. **Run the sample scripts**
   - To test ChromaDB queries:
     ```bash
     poetry run python samples/demo_chromadb_real.py
     ```
   - To run the hello world sample:
     ```bash
     poetry run python samples/demo_hello_world.py
     ```

## Sample Data

- `quickstart/`: the insurance claims table and claim letter used by the README and the [quickstart](../docs/quickstart.md).
- `cookbook/`: the support tickets table and evaluation cases used by the [cookbook](../docs/cookbook-dataset-analytics.md).

## Sample Scripts

- `demo_chromadb_real.py`: Demonstrates querying a ChromaDB SQLite file with natural language queries.
- `demo_hello_world.py`: Basic hello world test for the package.

## Notes
- Make sure the ChromaDB file (`chroma.sqlite3`) exists before running ChromaDB samples.
- These samples use chromadb directly, with its default embedding function. They are separate from ragsearch's ChromaDB mode (`setup(..., use_chromadb=True)`), which indexes a file with your configured embedding provider and replaces the named collection on every call, so do not point `setup()` at the sample collection if you want to keep its contents.
- You can modify the sample scripts to test your own queries or data.

For more information, see the main project README or documentation.
