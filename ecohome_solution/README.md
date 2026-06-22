# EcoHome Energy Advisor

An AI-powered energy optimization agent built with LangGraph that helps homeowners minimize electricity costs, maximize solar power usage, and reduce environmental impact.

## Project Overview

The EcoHome Energy Advisor is a multi-tool LangGraph agent that:
- Analyzes energy usage patterns and solar generation data
- Provides personalized recommendations for optimal device scheduling
- Suggests energy-saving strategies based on weather forecasts and electricity prices
- Helps customers maximize their solar power self-consumption
- Calculates potential savings from optimizations

## Architecture

```
User Query
    |
    v
[LangGraph Agent] <--> [System Prompt / Instructions]
    |
    |--- get_weather_forecast()     -> Weather conditions & solar potential
    |--- get_electricity_prices()   -> Time-of-use rate schedules
    |--- search_energy_tips()       -> RAG-based knowledge retrieval (ChromaDB)
    |--- query_energy_usage()       -> Historical consumption from SQLite
    |--- query_solar_generation()   -> Solar panel performance data
    |--- calculate_savings()        -> Cost/savings projections
    |
    v
Personalized Recommendation
```

## Setup

### Prerequisites
- Python 3.10+
- OpenAI API key

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Add your OpenAI API key to .env
```

### Database Setup

Run the notebooks in order:

```bash
jupyter nbconvert --to notebook --execute 01_db_setup.ipynb --output 01_db_setup.ipynb
jupyter nbconvert --to notebook --execute 02_rag_setup.ipynb --output 02_rag_setup.ipynb
```

Or open them in Jupyter and run interactively.

## Project Structure

```
ecohome_solution/
├── models/
│   ├── __init__.py
│   └── energy.py              # SQLAlchemy ORM models (EnergyUsage, SolarGeneration)
├── data/
│   ├── documents/             # Energy-saving knowledge base (7 documents)
│   │   ├── tip_energy_savings.txt
│   │   ├── tip_device_best_practices.txt
│   │   ├── tip_hvac_optimization.txt
│   │   ├── tip_smart_home_automation.txt
│   │   ├── tip_renewable_energy_integration.txt
│   │   ├── tip_seasonal_energy_management.txt
│   │   ├── tip_energy_storage_optimization.txt
│   │   └── tip_ev_charging_optimization.txt
│   ├── energy_data.db         # SQLite database (created after setup)
│   └── vectorstore/           # ChromaDB vector store (created after setup)
├── agent.py                   # LangGraph Energy Advisor agent
├── tools.py                   # Agent tools (weather, pricing, RAG, queries)
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── 01_db_setup.ipynb          # Database initialization notebook
├── 02_rag_setup.ipynb         # RAG pipeline setup notebook
├── 03_run_and_evaluate.ipynb  # Testing and evaluation notebook
└── README.md                  # This file
```

## Key Technologies

- **LangGraph**: Agent orchestration with tool-calling loop
- **LangChain**: LLM integration, tool decorators, embeddings
- **OpenAI GPT-4o**: Language model for reasoning and recommendations
- **ChromaDB**: Vector store for semantic search over energy tips
- **SQLAlchemy**: ORM for structured energy data queries
- **HuggingFace Embeddings**: all-MiniLM-L6-v2 for document embeddings

## Tools

| Tool | Purpose |
|------|---------|
| `get_weather_forecast` | Weather conditions and solar generation predictions |
| `get_electricity_prices` | Time-of-use rate schedules and demand response events |
| `search_energy_tips` | RAG search over energy optimization knowledge base |
| `query_energy_usage` | Historical device consumption and cost analysis |
| `query_solar_generation` | Solar panel performance and weather correlation |
| `calculate_savings` | Cost savings projections for load shifting |

## Evaluation

The evaluation framework in `03_run_and_evaluate.ipynb` measures:

- **Response Quality**: Accuracy, Relevance, Completeness, Usefulness
- **Tool Usage**: Appropriateness and Completeness of tool selection
- **Performance**: Response time per query

Run all 12 test cases covering: EV charging, thermostat settings, appliance scheduling, solar maximization, cost calculations, HVAC optimization, battery storage, multi-device scheduling, seasonal strategies, and usage pattern analysis.

## Python Version

- Python 3.12.8
- See `requirements.txt` for all package dependencies
