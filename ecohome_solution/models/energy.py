"""
Database models for the EcoHome Energy Advisor.
Defines SQLAlchemy ORM models for energy usage and solar generation data.
"""

from datetime import datetime
from sqlalchemy import Column, Integer, Float, String, DateTime, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class EnergyUsage(Base):
    """Model representing household energy consumption records."""

    __tablename__ = "energy_usage"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    device = Column(String, nullable=False)
    consumption_kwh = Column(Float, nullable=False)
    cost_usd = Column(Float, nullable=False)
    duration_hours = Column(Float, nullable=False)
    mode = Column(String, nullable=True)

    def __repr__(self):
        return (
            f"<EnergyUsage(device='{self.device}', "
            f"consumption={self.consumption_kwh} kWh, "
            f"cost=${self.cost_usd:.2f}, "
            f"timestamp='{self.timestamp}')>"
        )


class SolarGeneration(Base):
    """Model representing solar panel generation records."""

    __tablename__ = "solar_generation"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    generation_kwh = Column(Float, nullable=False)
    weather_condition = Column(String, nullable=False)
    temperature_f = Column(Float, nullable=True)
    panel_efficiency = Column(Float, nullable=True)

    def __repr__(self):
        return (
            f"<SolarGeneration(generation={self.generation_kwh} kWh, "
            f"weather='{self.weather_condition}', "
            f"timestamp='{self.timestamp}')>"
        )


def get_engine(db_path: str = "data/energy_data.db"):
    """Create and return a SQLAlchemy engine."""
    engine = create_engine(f"sqlite:///{db_path}", echo=False)
    return engine


def get_session(db_path: str = "data/energy_data.db"):
    """Create and return a SQLAlchemy session."""
    engine = get_engine(db_path)
    Session = sessionmaker(bind=engine)
    return Session()


def init_db(db_path: str = "data/energy_data.db"):
    """Initialize the database by creating all tables."""
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)
    return engine
