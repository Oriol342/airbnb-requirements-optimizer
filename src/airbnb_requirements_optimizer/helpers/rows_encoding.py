import re
import unicodedata

import pandas as pd


def clean_neighbourhood_name(name: str) -> str:
    """ 
    Cleans a neighbourhood name from all spaces, '-' and accents.

    Parameters
    ----------
    name: str
        The name to clean

    Results
    -------
    str
        The clean name.
    """ 
    if pd.isna(name):
        return "fora_bcn"

    nfkd_form = unicodedata.normalize('NFKD', name)
    text_sense_accents = "".join([c for c in nfkd_form if not unicodedata.combining(c)])
    
    clean_name = text_sense_accents.lower().strip()
    clean_name = clean_name.replace(' ', '_').replace('-', '_')
    
    return clean_name

def clean_property_name(name: str) -> str:
    """ 
    Cleans a property name from all spaces, '-' and accents.

    Parameters
    ----------
    name: str
        The name to clean

    Results
    -------
    str
        The clean name.
    """ 
    if pd.isna(name):
        return "no_property_info"

    nfkd_form = unicodedata.normalize('NFKD', name)
    text_sense_accents = "".join([c for c in nfkd_form if not unicodedata.combining(c)])
    
    clean_name = text_sense_accents.lower().strip()
    clean_name = clean_name.replace(' ', '_').replace('-', '_')
    
    return clean_name

def clean_room_name(name: str) -> str:
    """ 
    Cleans a room name from all spaces, '-' and accents.

    Parameters
    ----------
    name: str
        The name to clean

    Results
    -------
    str
        The clean name.
    """ 
    if pd.isna(name):
        return "no_room_info"

    nfkd_form = unicodedata.normalize('NFKD', name)
    text_sense_accents = "".join([c for c in nfkd_form if not unicodedata.combining(c)])
    
    clean_name = text_sense_accents.lower().strip()
    clean_name = clean_name.replace(' ', '_').replace('-', '_')
    
    return clean_name

def clean_price(s: str) -> float:
    """ 
    Cleans a price value of $ and ',' 

    Parameters
    ----------
    s: str
        The price string.

    Returns
    -------
    float
        The price value.
    """
    s = s.replace("$", "").strip()
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    return float(s)

def clean_amenities(name: str) -> str:
    """ 
    Cleans a amenitie name from all spaces, '-' and accents.

    Parameters
    ----------
    name: str
        The name to clean

    Results
    -------
    str
        The clean name.
    """ 
    nfkd_form = unicodedata.normalize('NFKD', name)
    text_sense_accents = "".join(
        c for c in nfkd_form if not unicodedata.combining(c)
    )

    clean_name = text_sense_accents.lower().strip()
    clean_name = clean_name.replace(' ', '_').replace('-', '_')
    clean_name = re.sub(r'[^a-z0-9_]', '', clean_name)

    if clean_name == '':
        print(name)

    return clean_name

def normalize_amenities_name(name: str) -> str:
    """ 
    Normalizes an amenity name, adding 'amenity_' as a prefix if it does not have it.

    Parameters
    ----------
    name: str
        The name to normalize.

    Returns
    -------
    str
        The nroamlized name.
    """ 
    return name if name.startswith('amenity_') else f'amenity_{name}'