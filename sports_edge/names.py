"""Nombres de equipos de la Premier: todas las fuentes se normalizan al estilo de football-data.co.uk."""
CANON = {
    "Manchester United": "Man United", "Man Utd": "Man United", "Manchester City": "Man City",
    "Tottenham Hotspur": "Tottenham", "Spurs": "Tottenham", "Newcastle United": "Newcastle",
    "Wolverhampton Wanderers": "Wolves", "Brighton and Hove Albion": "Brighton", "Brighton & Hove Albion": "Brighton",
    "West Ham United": "West Ham", "Nottingham Forest": "Nott'm Forest", "Nott'ham Forest": "Nott'm Forest",
    "Leeds United": "Leeds", "Leicester City": "Leicester", "Luton Town": "Luton", "AFC Bournemouth": "Bournemouth",
    "Ipswich Town": "Ipswich", "Hull City": "Hull", "Coventry City": "Coventry", "Norwich City": "Norwich",
    "Sheffield Utd": "Sheffield United", "Southampton FC": "Southampton",
}


def canon(name: str) -> str:
    name = (name or "").strip()
    return CANON.get(name, name)
