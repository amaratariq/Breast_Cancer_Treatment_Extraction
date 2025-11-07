import pandas as pd
from datetime import timedelta
import numpy as np
import re
import dateparser
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings('ignore')
tqdm.pandas()

import medspacy
from medspacy.ner import TargetRule
from medspacy.visualization import visualize_ent
from medspacy.io import DocConsumer
from nltk.tokenize import sent_tokenize, word_tokenize
import nltk



## removal of duplicate sentences within an interval
def remove_duplicate_sentences_within_interval(txt):
    txt = txt.replace('||', '|')
    sents = txt.split('|')
    sents = [" ".join(s.split()) for s in sents]
    sents = [s.lstrip(' ').rstrip(' ') for s in sents]
    sents = [re.sub(r'<[^>]*>', '', s) for s in sents]  ## removing text between < and >
    ## removal of duplicate sentences
    sents_w_no_duplicates = []
    for s in sents:
        new_sents = s.split('.')
        new_sents = [s.lstrip(' ').rstrip(' ') for s in new_sents]
        for ss in new_sents:
            if ss not in sents_w_no_duplicates:
                sents_w_no_duplicates.append(ss)
    return '|'.join(sents_w_no_duplicates)


## removal of duplicate sentences across intervals
def remove_duplicate_sentences_across_intervals(curated):
    '''
    This function removes duplicate sentences across interval for a patient based on the following criteria:
        - retains a sentence in 3 consecutive intervals
        - i.e. removing duplicate sentences across intervals - it sees across all intervals for patient and retains a sentence only in the first appeared interval and two consecutive intervals, removes in all future intervals
    '''
    curated['TEXT_processed'] = curated['TEXT'].copy()
    pats = curated['MRN'].unique()
    for p in pats:
        temp = curated[curated['MRN'] == p]
        ind = temp.index.tolist()
        
        sents_in_intervals = {}

        # find where each sentence appears
        for i in ind:
            txt = curated.loc[i, 'TEXT']
            if pd.isna(txt):
                continue
            sents = txt.split('|')
            sents = [s.strip() for s in sents]
            for s in sents:
                if s not in sents_in_intervals:
                    sents_in_intervals[s] = []
                sents_in_intervals[s].append(i)

        # find where to keep each sentence
        sents_retain_intervals = {}
        for s, appearances in sents_in_intervals.items():
            keep = []
            if appearances:
                keep.append(appearances[0])
                count = 1
                for j in range(1, len(appearances)):
                    if appearances[j] == appearances[j - 1] + 1 and count < 3:
                        keep.append(appearances[j])
                        count += 1
                    else:
                        break
            sents_retain_intervals[s] = set(keep)

        for i in ind:
            txt = curated.loc[i, 'TEXT']
            if pd.isna(txt):
                curated.loc[i, 'TEXT_processed'] = ''
                continue
            sents = txt.split('|')
            sents = [s.strip() for s in sents]
            new_sents = []
            for s in sents:
                if i in sents_retain_intervals.get(s, set()) and len(s)>0:
                    new_sents.append(s)
            curated.loc[i, 'TEXT_processed'] = '|'.join(new_sents)

    curated = curated.drop('TEXT', axis=1)
    curated = curated.rename(columns = {'TEXT_processed':'TEXT'})

    return curated


## removing sentences that have dates beyond the current interval
date_patterns = [
        r'\b\d{1,2}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{2,4}\b',                     
        r'\b\d{1,2}\s*[-/]\s*\w{3,9}\s*[-/]\s*\d{2,4}\b',                     
        r'\b\w{3,9}\s+\d{4}\b',                                              
        r'\b\d{1,2}\s*[-/]\s*\d{4}\b',                                       
        r'\b\d{4}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{1,2}\b',                      
        r'\b\d{1,2}(st|nd|rd|th)?\s+\w{3,9}\s+\d{4}\b',                      
        r'\b\w{3,9}\s+\d{1,2},\s*\d{4}\b',                                   
        r'\b\d{1,2}(st|nd|rd|th)?\s+of\s+\w{3,9},\s*\d{4}\b',                
        r'\b\d{4}\s+\w{3,9}\s+\d{1,2}\b',                                    
        r'\b\d{1,2}\.\d{1,2}\.\d{2,4}\b',                                    
        r'\b\d{4}\.\d{1,2}\.\d{1,2}\b',                                      
        r'\b(Q[1-4]|[1-4](st|nd|rd|th)?\s+Quarter)\s+\d{4}\b',               
        r'\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day,\s+\w{3,9}\s+\d{1,2},\s*\d{4}\b',
        r'\b(19[8-9][0-9]|20[0-2][0-9]|2025)\b',
        r'\b\d{1,2}\s*[A-Za-z]{3}\s*\d{2}\b',
        r'\b\d{1,2}/\d{2,4}\b',
    ]

def extract_date(sentence):
    for pattern in date_patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            date_str = match.group().strip()
            try:
                parsed_date = dateparser.parse(date_str)
                if parsed_date:
                    parsed_date = parsed_date.replace(tzinfo=None)
                    return True, parsed_date
            except:
                pass
    return False, None

def filtering_sentences_with_old_date(text, st_date, ed_date):
    sents = text.split('|')
    st_date = pd.to_datetime(st_date).replace(tzinfo=None)
    ed_date = pd.to_datetime(ed_date).replace(tzinfo=None)
    new_sents = []
    for s in sents:
        found, ext_date = extract_date(s)
        # if found and st_date <= ext_date <= ed_date:  ## to remove all sentences beyond the current interval
        if found and st_date - timedelta(days=365) <= ext_date <= ed_date:   ## retain sentences if the date in sentence is within 1 year of current interval
            new_sents.append(s)
        if not found:   ## if 'false', it means that the sentence does not have any date and hence it has to be retained.
            new_sents.append(s)
    return '|'.join(new_sents)

def process_each_row(row):
    return filtering_sentences_with_old_date(row['TEXT'], row['ST_DATE'], row['ED_DATE'])

def parallellization_filtering_sentences_with_old_date(df):
    with Pool(cpu_count()) as pool:
        results = pool.map(process_each_row, [row for i, row in df.iterrows()])
    return results

## ## the following functions removes the history, uncertain sentences; it also removes discussion and planning sentences
def replace_dr_mr(txt):
    if isinstance(txt, float) or txt=='' or pd.isna(txt) or txt is None:
        return txt
    if "Dr.|" in txt:
        txt = txt.replace("Dr.|", "Dr ")
    if "Mrs.|" in txt:
        txt = txt.replace("Mrs.|", "Mrs ")
    return txt

def find_sentence_tense(txt): 
    if isinstance(txt, float) or txt=='' or pd.isna(txt) or txt is None:
        return txt, txt, txt, txt

    nlp = medspacy.load()
    target_matcher = nlp.get_pipe("medspacy_target_matcher")
    target_rules = [
                    TargetRule("surgery", "SURGERY"),
                    TargetRule("lumpectomy", "SURGERY"),
                    TargetRule("quadrantectomy", "SURGERY"),
                    TargetRule("left partial mastectomy", "SURGERY"),
                    TargetRule("right partial mastectomy", "SURGERY"),
                    TargetRule("partial mastectomy", "SURGERY"),
                    TargetRule("Partial mastectomy NEC", "SURGERY"),
                    TargetRule("mastectomy", "SURGERY"),
                    TargetRule("sentinel lymph node biopsy", "SURGERY"),
                    TargetRule("sentinel lymph node", "SURGERY"),
                    TargetRule("axillary lymph node dissection", "SURGERY"),
                    TargetRule("radiation", "RADIATION"),
                    TargetRule("radiation therapy", "RADIATION"),
                    TargetRule("photoradiation therapy", "RADIATION"),
                    TargetRule("Deep radiation therapy", "RADIATION"),
                    TargetRule("radiation therapy site", "RADIATION"),
                    TargetRule("chemoradiation therapy", "RADIATION"),
                    TargetRule("LEAD radiation therapy", "RADIATION"),
                    TargetRule("radiation therapy depth", "RADIATION"),
                    TargetRule("Boost radiation therapy", "RADIATION"),
                    TargetRule("care radiation therapy", "RADIATION"),
                    TargetRule("Gamma radiation therapy", "RADIATION"),
                    TargetRule("radiation teletherapy", "RADIATION"),
                    TargetRule("Brachytherapy", "RADIATION"),
                    TargetRule("radiotherapy", "RADIATION"),
                    TargetRule("conformal radiotherapy", "RADIATION"),
                    TargetRule("Intraoperative radiation therapy", "RADIATION"),
                    TargetRule("postoperative radiation therapy", "RADIATION"),
                    TargetRule("chemotherapy", "CHEMOTHERAPY"),
                    TargetRule("Neoadjuvant", "CHEMOTHERAPY"),
                    TargetRule("IV chemotherapy", "CHEMOTHERAPY"),
                    TargetRule("hormone therapy", "HORMONE THERAPY"),
                    TargetRule("estrogen receptor modulators", "HORMONE THERAPY"),
                    TargetRule("SERDs", "HORMONE THERAPY"),
                    TargetRule("oestrogen", "HORMONE THERAPY"),
                    TargetRule("estrogen", "HORMONE THERAPY"),
                    TargetRule("estrogenic", "HORMONE THERAPY"),
                    TargetRule("Eureceptor", "HORMONE THERAPY"),
                    TargetRule("hormonal therapy", "HORMONE THERAPY"),
                    TargetRule("hormone therapy", "HORMONE THERAPY"),
                    TargetRule("hormonal treatment", "HORMONE THERAPY"),
                    TargetRule("Immunotherapy", "IMMUNOTHERAPY"),
                    TargetRule("targeted therapy", "IMMUNOTHERAPY"),
                    TargetRule("capecitabine", "CHEMOTHERAPY"),
                    TargetRule("carboplatin", "CHEMOTHERAPY"),
                    TargetRule("d4-cyclophosphamide", "CHEMOTHERAPY"),
                    TargetRule("cyclophosphamide", "CHEMOTHERAPY"),
                    TargetRule("docetaxel", "CHEMOTHERAPY"),
                    TargetRule("doxorubicinol", "CHEMOTHERAPY"),
                    TargetRule("doxorubicin", "CHEMOTHERAPY"),
                    TargetRule("Aldoxorubicin", "CHEMOTHERAPY"),
                    TargetRule("Tepirubicin", "CHEMOTHERAPY"),
                    TargetRule("fluorouracil", "CHEMOTHERAPY"),
                    TargetRule("Methotrexate", "CHEMOTHERAPY"),
                    TargetRule("methotrexate", "CHEMOTHERAPY"),
                    TargetRule("paclitaxel", "CHEMOTHERAPY"),
                    TargetRule("anastrozole", "HORMONE THERAPY"),
                    TargetRule("estradiols", "HORMONE THERAPY"),
                    TargetRule("Testradiol", "HORMONE THERAPY"),
                    TargetRule("Oestradiol", "HORMONE THERAPY"),
                    TargetRule("exemestane", "HORMONE THERAPY"),
                    TargetRule("goserelin", "HORMONE THERAPY"),
                    TargetRule("letrozole", "HORMONE THERAPY"),
                    TargetRule("leuprolide", "HORMONE THERAPY"),
                    TargetRule("tamoxifen", "HORMONE THERAPY"),
                    TargetRule("atezolizumab", "IMMUNOTHERAPY"),
                    TargetRule("nivolumab", "IMMUNOTHERAPY"),
                    TargetRule("pembrolizumab", "IMMUNOTHERAPY"),
                    TargetRule("lapatinib", "IMMUNOTHERAPY"),
                    TargetRule("apatinib", "IMMUNOTHERAPY"),
                    TargetRule("pertuzumab", "IMMUNOTHERAPY"),
                    TargetRule("trastuzumab", "IMMUNOTHERAPY"),
                    TargetRule("abemaciclib", "IMMUNOTHERAPY"),
                    TargetRule("neratinib", "IMMUNOTHERAPY"),
                    TargetRule("olaparib", "IMMUNOTHERAPY"),
                    TargetRule("palbociclib", "IMMUNOTHERAPY"),
                    TargetRule("ribociclib", "IMMUNOTHERAPY"),
                    TargetRule("talazoparib", "IMMUNOTHERAPY"),
                ]
    target_matcher.add(target_rules)

    # sents = txt.split('|')
    new_sents = re.split(r'[|.]', txt)
    # print(new_sents)
    sents = []
    dup = set()
    for s in new_sents:
        s = s.strip()
        s = " ".join(s.split())
        if s and s not in dup:
            dup.add(s)
            sents.append(s+'. ')
    
    current_sents = []
    current_dup = set()

    for t in sents:
        doc = nlp(t.lower())
        doc_consumer = DocConsumer(nlp, dtypes=("ents", "context", "section", "doc"))
        doc = doc_consumer(doc)
        # labels = [ent.label_ for ent in doc.ents]
        for ent in doc.ents:
            sent_text = ent.sent.text.strip()
            is_negated = ent._.is_negated
            is_uncertain = ent._.is_uncertain
            is_historical = ent._.is_historical   ## to identify the past sentences (history)
            is_hypothetical = ent._.is_hypothetical
            is_family = ent._.is_family
            # print(is_negated, is_uncertain, is_historical, is_hypothetical, is_family)
            
            ## do nothing if not-current
            if is_historical or is_uncertain or is_hypothetical or is_family:
                continue

            ## current sent
            if sent_text not in current_dup:
                current_dup.add(sent_text)
                current_sents.append(sent_text)
                # print("CURRENT: ", ent.sent.text)

    return ' '.join(current_sents)

def check_words(s):
    current_words = ["continue", "continuing", "ongoing", "completed", "undergoing", "taking"]
    lab = any([True for w in current_words if w in s])
    return lab

def clean_text(txt):
    if isinstance(txt, float) or txt=='' or pd.isna(txt) or txt is None:
        return txt
    sents = txt.split('.')
    sents = [s.strip() for s in sents]
    new_sents = []
    for s in sents:
        sl = s.lower()
        if "discussed" in sl or "discussion" in sl or "discuss" in sl or "will plan" in sl:
            lab = check_words(sl)
            if not lab:
                continue
        new_sents.append(s)
    return '. '.join(new_sents)



def remove_history_discussion(df):
    text_cols = ["TEXT"]
    for t in text_cols:
        df[t] = df[t].apply(replace_dr_mr)

    new_cols = ['current']
    for t in text_cols:
        for c in new_cols:
            df[t+'_'+f'{c}'] = None

    for i, row in tqdm(df.iterrows(), total=len(df)):
        for t in text_cols:
            current_sents = find_sentence_tense(row[t])
            to_update = [t+'_'+c for c in new_cols]
            df.loc[i, to_update] = current_sents
        
    for i, row in tqdm(df.iterrows(), total=len(df)):
        for t in text_cols:
            current = clean_text(row[t+'_current'])
            df.at[i, t+'_current'] = current
    
    return df
    


def curated_text_postprocessing(curated):
    '''
    This function cleans the curated text. It performs the following:
        - removes duplicate sentences within an interval
        - removes duplicate sentences across intervals of a patient
        - removes sentences that fall beyond the current interval - first identifies the sentences that have dates mentioned and if the date is mentioned it checks the date with current interval. If the sentence is beyond the current interval, it will be removed.
        - removes sentences that have phrases like "status post", "demographic information".
        - removes history, uncertain and discussion sentences.
    '''
    print("length of input curated notes:", len(curated))
    curated['TEXT'].replace('', np.nan, inplace=True)
    curated = curated[curated['TEXT'].notna()]
    print("Number of rows to be processed (after removing null rows): ", len(curated))
    curated['TEXT'] = curated['TEXT'].apply(remove_duplicate_sentences_within_interval)

    curated['TEXT_processed'] = curated['TEXT']
    
    ## removal of sentences across intervals
    curated = remove_duplicate_sentences_across_intervals(curated)
    curated = curated[curated['TEXT'].notna()]
    ## removal of sentences based on extracted date
    curated['ST_DATE'] = pd.to_datetime(curated['ST_DATE'])
    curated['ED_DATE'] = pd.to_datetime(curated['ED_DATE'])
    curated['TEXT_cleaned_2'] = parallellization_filtering_sentences_with_old_date(curated)
    curated = curated.drop('TEXT', axis=1)
    curated = curated.rename(columns = {'TEXT_cleaned_2':'TEXT'})
    curated = curated[curated['TEXT'].notna()]

    ## removal of sentences that have words like "status post", "demographic information"
    curated['TEXT'] = curated['TEXT'].str.replace('s/p', "status post", case=False)
    phrases_to_check = ["status post", "demographic information"]
    for w in phrases_to_check:
        indices = curated[curated['TEXT'].str.contains(w, case=False, na=False)].index.tolist()
        for i in indices:
            sents = curated.loc[i, 'TEXT'].split('|')
            new_sents = []
            for s in sents:
                if w in s.lower():
                    found, ext_date = extract_date(s)
                    if not found:   ## remove sentence only if it doesnt have date. if date is present, it will be current interval only as we have already removed other interval date sentences
                        continue
                new_sents.append(s)
            if len(new_sents)==0:
                curated.loc[i, 'TEXT'] = '|'.join(sents)
            else:
                curated.loc[i, 'TEXT'] = '|'.join(new_sents)
    
    curated = curated[curated['TEXT'].notna()]

    ## removing past (histroy), uncertain sentences; discussion, planning sections
    curated = remove_history_discussion(curated)

    curated = curated.drop('TEXT', axis=1)
    curated = curated.rename(columns = {'TEXT_current':'TEXT'})
    curated = curated[curated['TEXT'].notna()]
    curated = curated[curated['TEXT']!='']
    print("Number of rows for treatment extraction: ", len(curated))

    return curated

