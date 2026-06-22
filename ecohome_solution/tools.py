"""
Tools for the EcoHome Energy Advisor agent.
Provides weather forecasts, electricity pricing, energy usage queries,
solar generation data, and RAG-based energy tips search.
"""

import os
import random
from datetime import datetime, timedelta
from typing import Optional

from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker

from models.energy import EnergyUsage, SolarGeneration

# --- Configuration ---
DB_PATH = os.path.join(os.path.dirname(__file__), "data", "energy_data.db")
VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "data", "vectorstore")


def _get_db_session():
    """Get a SQLAlchemy session for the energy database."""
    engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
    Session = sessionmaker(bind=engine)
    return Session()


# =============================================
# Tool 1: Weather Forecast
# =============================================

@tool
def get_weather_forecast(day: str = "today", num_days: int = 3) -> str:
    """
    Get the weather forecast for the specified day or number of upcoming days.
    Provides temperature, conditions, cloud cover, and solar generation potential.

    Args:
        day: The starting day for the forecast ('today', 'tomorrow', or a weekday name like 'Monday').
        num_days: Number of days to forecast (1-7). Default is 3.

    Returns:
        A formatted weather forecast string with hourly solar generation estimates.
    """
    random.seed(hash(day + str(datetime.now().date())))

    base_date = datetime.now()
    if day.lower() == "tomorrow":
        base_date += timedelta(days=1)
    elif day.lower() not in ("today", ""):
        weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        if day.lower() in weekdays:
            target = weekdays.index(day.lower())
            current = base_date.weekday()
            diff = (target - current) % 7
            if diff == 0:
                diff = 7
            base_date += timedelta(days=diff)

    num_days = max(1, min(7, num_days))

    conditions_pool = [
        ("Clear", 0.95, 85, 95),
        ("Mostly Sunny", 0.85, 80, 92),
        ("Partly Cloudy", 0.65, 75, 88),
        ("Mostly Cloudy", 0.35, 70, 82),
        ("Overcast", 0.15, 68, 78),
        ("Rainy", 0.10, 65, 75),
    ]

    forecast_lines = ["WEATHER FORECAST", "=" * 40]

    for d in range(num_days):
        current_date = base_date + timedelta(days=d)
        day_name = current_date.strftime("%A, %B %d")

        condition_name, solar_factor, temp_low, temp_high = random.choice(
            conditions_pool[:4]
        )
        temp_low += random.randint(-3, 3)
        temp_high += random.randint(-3, 5)
        solar_factor *= random.uniform(0.9, 1.1)
        solar_factor = min(1.0, solar_factor)

        peak_solar_kwh = round(8.0 * solar_factor, 1)
        daily_total_kwh = round(peak_solar_kwh * 6.5, 1)

        forecast_lines.append(f"\n{day_name}")
        forecast_lines.append(f"  Condition: {condition_name}")
        forecast_lines.append(f"  Temperature: {temp_low}F - {temp_high}F")
        forecast_lines.append(f"  Solar Factor: {solar_factor:.0%}")
        forecast_lines.append(f"  Est. Peak Solar Output: {peak_solar_kwh} kW")
        forecast_lines.append(f"  Est. Daily Solar Generation: {daily_total_kwh} kWh")
        forecast_lines.append(f"  Best Solar Hours: 10 AM - 3 PM")

        if solar_factor >= 0.8:
            forecast_lines.append(f"  Recommendation: Excellent day for solar! Schedule high-draw devices 10AM-3PM.")
        elif solar_factor >= 0.5:
            forecast_lines.append(f"  Recommendation: Moderate solar day. Prioritize essential loads during peak hours.")
        else:
            forecast_lines.append(f"  Recommendation: Low solar expected. Shift loads to off-peak grid hours.")

    return "\n".join(forecast_lines)


# =============================================
# Tool 2: Electricity Prices
# =============================================

@tool
def get_electricity_prices(day: str = "today") -> str:
    """
    Get electricity pricing schedule for the specified day.
    Shows time-of-use rates, peak/off-peak periods, and cost optimization windows.

    Args:
        day: The day to get pricing for ('today', 'tomorrow', or a weekday name).

    Returns:
        A formatted electricity pricing schedule with rate tiers and recommendations.
    """
    random.seed(hash(day + str(datetime.now().date())))

    base_rate = 0.15
    # Seasonal adjustment (summer = higher)
    month = datetime.now().month
    seasonal_mult = 1.2 if month in (6, 7, 8) else 1.0 if month in (3, 4, 5, 9, 10) else 0.9

    off_peak_rate = round(0.08 * seasonal_mult, 3)
    mid_peak_rate = round(0.15 * seasonal_mult, 3)
    on_peak_rate = round(0.32 * seasonal_mult, 3)
    super_peak_rate = round(0.45 * seasonal_mult, 3)

    # Add slight daily variability
    variability = random.uniform(0.95, 1.05)
    off_peak_rate = round(off_peak_rate * variability, 3)
    mid_peak_rate = round(mid_peak_rate * variability, 3)
    on_peak_rate = round(on_peak_rate * variability, 3)
    super_peak_rate = round(super_peak_rate * variability, 3)

    lines = [
        f"ELECTRICITY PRICING - {day.upper()}",
        "=" * 40,
        "",
        "TIME-OF-USE RATE SCHEDULE:",
        f"  Off-Peak (12 AM - 7 AM):    ${off_peak_rate:.3f}/kWh",
        f"  Mid-Peak (7 AM - 4 PM):     ${mid_peak_rate:.3f}/kWh",
        f"  On-Peak  (4 PM - 9 PM):     ${on_peak_rate:.3f}/kWh",
        f"  Mid-Peak (9 PM - 12 AM):    ${mid_peak_rate:.3f}/kWh",
        "",
        "DEMAND RESPONSE EVENTS:",
    ]

    # Randomly add a demand response event
    if random.random() > 0.6:
        event_start = random.randint(14, 17)
        event_end = event_start + 2
        lines.append(f"  WARNING: Demand response event {event_start}:00 - {event_end}:00")
        lines.append(f"  Super-Peak Rate: ${super_peak_rate:.3f}/kWh during event")
    else:
        lines.append("  No demand response events scheduled.")

    lines.extend([
        "",
        "COST OPTIMIZATION WINDOWS:",
        f"  Cheapest:  12 AM - 7 AM (${off_peak_rate:.3f}/kWh) - Best for EV charging, water heating",
        f"  Moderate:  7 AM - 4 PM (${mid_peak_rate:.3f}/kWh) - Good with solar offset",
        f"  Expensive: 4 PM - 9 PM (${on_peak_rate:.3f}/kWh) - Minimize grid usage",
        "",
        "SAVINGS POTENTIAL:",
        f"  Shifting 10 kWh from peak to off-peak saves: ${(on_peak_rate - off_peak_rate) * 10:.2f}/day",
        f"  Monthly savings potential (30 days): ${(on_peak_rate - off_peak_rate) * 10 * 30:.2f}",
    ])

    return "\n".join(lines)


# =============================================
# Tool 3: Search Energy Tips (RAG)
# =============================================

@tool
def search_energy_tips(query: str, num_results: int = 3) -> str:
    """
    Search the energy-saving knowledge base for relevant tips and best practices.
    Uses vector similarity search on curated energy optimization documents.

    Args:
        query: The search query about energy savings, device optimization, etc.
        num_results: Number of relevant tips to return (1-5). Default is 3.

    Returns:
        Relevant energy-saving tips and best practices from the knowledge base.
    """
    num_results = max(1, min(5, num_results))

    try:
        # Initialize embedding function
        embedding_function = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Load existing vector store
        if not os.path.exists(VECTORSTORE_DIR) or not os.listdir(VECTORSTORE_DIR):
            return "Error: Vector store not initialized. Please run 02_rag_setup.ipynb first."

        vectorstore = Chroma(
            persist_directory=VECTORSTORE_DIR,
            embedding_function=embedding_function,
            collection_name="energy_tips",
        )

        # Search for relevant documents
        results = vectorstore.similarity_search_with_score(query, k=num_results)

        if not results:
            return "No relevant energy tips found for your query."

        lines = [
            f"ENERGY TIPS - Results for: '{query}'",
            "=" * 50,
        ]

        for i, (doc, score) in enumerate(results, 1):
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            relevance = max(0, min(100, int((1 - score) * 100)))
            lines.append(f"\nTip {i} (Relevance: {relevance}%) [{source}]:")
            lines.append(f"  {doc.page_content.strip()}")
            lines.append("")

        return "\n".join(lines)

    except Exception as e:
        return f"Error searching energy tips: {str(e)}"


# =============================================
# Tool 4: Query Energy Usage Data
# =============================================

@tool
def query_energy_usage(
    device: Optional[str] = None,
    days: int = 7,
    metric: str = "summary",
) -> str:
    """
    Query historical energy usage data from the database.
    Provides consumption, cost, and usage pattern analysis.

    Args:
        device: Filter by device name (e.g., 'HVAC', 'EV_Charger', 'Pool_Pump').
                Use None for all devices.
        days: Number of days of history to query (1-30). Default is 7.
        metric: Type of analysis - 'summary', 'hourly', 'daily', or 'cost'.

    Returns:
        Formatted energy usage data and analysis.
    """
    days = max(1, min(30, days))

    try:
        session = _get_db_session()
        cutoff_date = datetime(2024, 6, 30) - timedelta(days=days)

        query = session.query(EnergyUsage).filter(EnergyUsage.timestamp >= cutoff_date)
        if device:
            query = query.filter(EnergyUsage.device == device)

        records = query.all()

        if not records:
            return f"No energy usage data found for the specified criteria."

        total_kwh = sum(r.consumption_kwh for r in records)
        total_cost = sum(r.cost_usd for r in records)
        avg_kwh_per_day = total_kwh / days

        lines = [
            f"ENERGY USAGE REPORT ({days} days)",
            "=" * 40,
        ]

        if device:
            lines.append(f"Device: {device}")
        lines.append(f"Records: {len(records)}")
        lines.append(f"Total Consumption: {total_kwh:.1f} kWh")
        lines.append(f"Total Cost: ${total_cost:.2f}")
        lines.append(f"Avg Daily Consumption: {avg_kwh_per_day:.1f} kWh/day")
        lines.append(f"Avg Cost per kWh: ${total_cost / total_kwh:.3f}" if total_kwh > 0 else "")

        if metric == "hourly":
            lines.append("\nHOURLY BREAKDOWN (avg kWh):")
            hourly = {}
            for r in records:
                h = r.timestamp.hour
                hourly.setdefault(h, []).append(r.consumption_kwh)
            for h in sorted(hourly.keys()):
                avg = sum(hourly[h]) / len(hourly[h])
                lines.append(f"  {h:02d}:00 - {avg:.2f} kWh avg")

        elif metric == "daily":
            lines.append("\nDAILY BREAKDOWN:")
            daily = {}
            for r in records:
                d = r.timestamp.date()
                daily.setdefault(d, {"kwh": 0, "cost": 0})
                daily[d]["kwh"] += r.consumption_kwh
                daily[d]["cost"] += r.cost_usd
            for d in sorted(daily.keys())[-7:]:
                lines.append(f"  {d}: {daily[d]['kwh']:.1f} kWh, ${daily[d]['cost']:.2f}")

        elif metric == "cost":
            lines.append("\nCOST ANALYSIS BY DEVICE:")
            device_costs = {}
            for r in records:
                device_costs.setdefault(r.device, {"kwh": 0, "cost": 0})
                device_costs[r.device]["kwh"] += r.consumption_kwh
                device_costs[r.device]["cost"] += r.cost_usd
            for dev in sorted(device_costs.keys(), key=lambda x: device_costs[x]["cost"], reverse=True):
                d = device_costs[dev]
                lines.append(f"  {dev}: {d['kwh']:.1f} kWh, ${d['cost']:.2f}")
        else:
            # Summary includes device breakdown
            lines.append("\nDEVICE BREAKDOWN:")
            device_totals = {}
            for r in records:
                device_totals.setdefault(r.device, {"kwh": 0, "cost": 0, "count": 0})
                device_totals[r.device]["kwh"] += r.consumption_kwh
                device_totals[r.device]["cost"] += r.cost_usd
                device_totals[r.device]["count"] += 1
            for dev in sorted(device_totals.keys(), key=lambda x: device_totals[x]["kwh"], reverse=True):
                d = device_totals[dev]
                pct = (d["kwh"] / total_kwh * 100) if total_kwh > 0 else 0
                lines.append(f"  {dev}: {d['kwh']:.1f} kWh ({pct:.0f}%), ${d['cost']:.2f}")

        session.close()
        return "\n".join(lines)

    except Exception as e:
        return f"Error querying energy usage: {str(e)}"


# =============================================
# Tool 5: Query Solar Generation Data
# =============================================

@tool
def query_solar_generation(days: int = 7, metric: str = "summary") -> str:
    """
    Query historical solar panel generation data.
    Provides generation totals, weather correlation, and efficiency analysis.

    Args:
        days: Number of days of history to query (1-30). Default is 7.
        metric: Type of analysis - 'summary', 'hourly', or 'daily'.

    Returns:
        Formatted solar generation data and analysis.
    """
    days = max(1, min(30, days))

    try:
        session = _get_db_session()
        cutoff_date = datetime(2024, 6, 30) - timedelta(days=days)

        records = (
            session.query(SolarGeneration)
            .filter(SolarGeneration.timestamp >= cutoff_date)
            .all()
        )

        if not records:
            return "No solar generation data found for the specified period."

        total_gen = sum(r.generation_kwh for r in records)
        avg_daily_gen = total_gen / days
        avg_efficiency = sum(r.panel_efficiency for r in records if r.panel_efficiency) / len(records)

        lines = [
            f"SOLAR GENERATION REPORT ({days} days)",
            "=" * 40,
            f"Total Generation: {total_gen:.1f} kWh",
            f"Avg Daily Generation: {avg_daily_gen:.1f} kWh/day",
            f"Avg Panel Efficiency: {avg_efficiency:.1%}",
        ]

        # Weather correlation
        weather_gen = {}
        for r in records:
            weather_gen.setdefault(r.weather_condition, []).append(r.generation_kwh)

        lines.append("\nGENERATION BY WEATHER:")
        for condition in sorted(weather_gen.keys()):
            vals = weather_gen[condition]
            avg = sum(vals) / len(vals)
            lines.append(f"  {condition}: {avg:.2f} kWh avg ({len(vals)} hours)")

        if metric == "hourly":
            lines.append("\nHOURLY GENERATION (avg kWh):")
            hourly = {}
            for r in records:
                h = r.timestamp.hour
                hourly.setdefault(h, []).append(r.generation_kwh)
            for h in sorted(hourly.keys()):
                avg = sum(hourly[h]) / len(hourly[h])
                bar = "#" * int(avg * 2)
                lines.append(f"  {h:02d}:00 - {avg:.2f} kWh {bar}")

        elif metric == "daily":
            lines.append("\nDAILY GENERATION:")
            daily = {}
            for r in records:
                d = r.timestamp.date()
                daily.setdefault(d, 0)
                daily[d] += r.generation_kwh
            for d in sorted(daily.keys())[-7:]:
                lines.append(f"  {d}: {daily[d]:.1f} kWh")

        session.close()
        return "\n".join(lines)

    except Exception as e:
        return f"Error querying solar generation: {str(e)}"


# =============================================
# Tool 6: Calculate Savings
# =============================================

@tool
def calculate_savings(
    kwh_shifted: float,
    from_period: str = "peak",
    to_period: str = "off_peak",
    days: int = 30,
) -> str:
    """
    Calculate potential cost savings from shifting energy usage between rate periods.

    Args:
        kwh_shifted: Amount of energy (kWh) to shift per day.
        from_period: Current rate period ('peak', 'mid_peak', 'off_peak').
        to_period: Target rate period ('peak', 'mid_peak', 'off_peak', 'solar').
        days: Number of days to calculate savings over. Default is 30.

    Returns:
        Detailed savings calculation with monthly and annual projections.
    """
    rates = {
        "off_peak": 0.08,
        "mid_peak": 0.15,
        "peak": 0.32,
        "solar": 0.0,
    }

    from_rate = rates.get(from_period, 0.32)
    to_rate = rates.get(to_period, 0.08)

    if to_rate >= from_rate:
        return (
            f"No savings: Target period (${to_rate:.3f}/kWh) is not cheaper than "
            f"current period (${from_rate:.3f}/kWh)."
        )

    daily_savings = kwh_shifted * (from_rate - to_rate)
    period_savings = daily_savings * days
    annual_savings = daily_savings * 365
    co2_saved_kg = kwh_shifted * 0.42 * days  # avg grid CO2 factor

    lines = [
        "SAVINGS CALCULATION",
        "=" * 40,
        f"Energy Shifted: {kwh_shifted:.1f} kWh/day",
        f"From: {from_period} (${from_rate:.3f}/kWh)",
        f"To: {to_period} (${to_rate:.3f}/kWh)",
        f"Rate Difference: ${from_rate - to_rate:.3f}/kWh",
        "",
        "PROJECTED SAVINGS:",
        f"  Daily:   ${daily_savings:.2f}",
        f"  {days}-Day:  ${period_savings:.2f}",
        f"  Annual:  ${annual_savings:.2f}",
        "",
        "ENVIRONMENTAL IMPACT:",
        f"  CO2 Avoided ({days} days): {co2_saved_kg:.1f} kg",
        f"  CO2 Avoided (annual): {kwh_shifted * 0.42 * 365:.1f} kg",
        f"  Equivalent trees planted: {kwh_shifted * 0.42 * 365 / 22:.0f}",
    ]

    return "\n".join(lines)


def get_all_tools() -> list:
    """Return all available tools for the EcoHome Energy Advisor agent."""
    return [
        get_weather_forecast,
        get_electricity_prices,
        search_energy_tips,
        query_energy_usage,
        query_solar_generation,
        calculate_savings,
    ]
