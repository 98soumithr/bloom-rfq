"""Conservative extraction of explicit drawing callouts, not inferred sizes."""
import re
from .schema import Evidence, Status

def extract_drawing_callouts(record, pages):
    for page in pages:
        name=re.search(r'(?im)^\s*PRODUCT NAME\s*:?\s*\n([^\n]+)',page.text or '')
        if name and re.search(r'(?i)\b(PENDANT|SCONCE|LAMP|CHANDELIER|LIGHT)\b',name.group(1)):
            value=name.group(1).strip()
            previous=record.fields['fixture_type'].value
            record.set_field('fixture_type',value,raw=value,status=Status.CONFIRMED,confidence=.95,
                evidence=[Evidence('fixture_type',value,page.number,source=page.text_source,confidence=.95,label='product name')],overwrite=True)
            if record.fields['description'].value == previous:
                record.set_field('description',value,raw=value,status=Status.CONFIRMED,confidence=.95,
                    evidence=[Evidence('description',value,page.number,source=page.text_source,confidence=.95,label='explicit product name')],overwrite=True)
        if page.page_role != 'drawing':
            continue
        text=page.text or ''
        if not re.search(r'(?i)\b(?:PLAN|FRONT|SECTION|SIDE)\s+(?:VIEW|SECTION)\b',text):
            continue
        patterns={
            'lamping': r'\bE\d{2}\s*[-–]\s*[A-Z]\d{1,3}\s+BULB\b',
            'shade': r'\b(?:MILK|OPAL|FROSTED|CLEAR)\s+GLASS\s+DIFFUSER\b',
            'cord_color': r'\b(CLEAR|BLACK|WHITE)\s+CORD\s+SAMPLES?\b',
            'material': r'\b(?:AGED\s+PATINAED\s+)?(BRASS)\s+(?:SOLID\s+)?METAL\b',
        }
        for key,pattern in patterns.items():
            if record.fields[key].value is not None:
                continue
            match=re.search(pattern,text,re.I)
            if match:
                value=match.group(1) if key in {'cord_color','material'} else match.group(0)
                record.set_field(key,value,raw=match.group(0),status=Status.CONFIRMED,confidence=.9,
                    evidence=[Evidence(key,match.group(0),page.number,source=page.text_source,confidence=.9,label='explicit drawing callout')])
        if page.dimension_callouts and record.fields['dimensions_drawing'].value is None:
            value='DRAWING CALLOUTS: ' + '; '.join(x['text'] for x in page.dimension_callouts)
            record.set_field('dimensions_drawing',value,raw=value,status=Status.CONFIRMED,confidence=.9,
                evidence=[Evidence('dimensions_drawing',x['text'],page.number,bbox=x['bbox'],source='native_dimension_geometry',confidence=.9,label='printed drawing dimension') for x in page.dimension_callouts])
        if re.search(r'(?i)FINAL HANG HEIGHT TO BE CONFIRMED',text):
            f=record.fields['dimensions_drawing']
            note='FINAL HANG HEIGHT TO BE CONFIRMED BY DESIGNER PRIOR TO FABRICATION'
            if f.value and note not in f.value:f.value+='\n'+note
        if record.fields['dimensions_drawing'].value is None:
            record.flags.append(f'drawing dimensions require manual review on page {page.number}; dimension labels or fractions could not be reliably associated')
