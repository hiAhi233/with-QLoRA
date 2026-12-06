"""Build an auditable anatomy vocabulary from reference reports, without changing them.

Outputs are lexical resources, not verified segmentations or clinical ground truth.
Uses the existing bilingual audit JSONL rather than reopening private workbooks.
"""
import collections
import hashlib
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/anatomy_lexicon_20261206'

# Canonical concepts are a curated prior; counts and observed aliases come from reports.
# Regex alternatives are intentionally explicit: a bare "lobe" has no organ identity.
SPEC = r'''
brain|脑|organ|brain|brain
cerebral_hemisphere|大脑半球|region|brain|cerebral hemispheres?;cerebrum
frontal_lobe|额叶|lobe|brain|frontal lobes?;frontal regions?
parietal_lobe|顶叶|lobe|brain|parietal lobes?;parietal regions?
temporal_lobe|颞叶|lobe|brain|temporal lobes?;temporal regions?
occipital_lobe|枕叶|lobe|brain|occipital lobes?;occipital regions?
insula|岛叶|region|brain|insula;insular lobes?;insular regions?;insular cortex
basal_ganglia|基底节|region_group|brain|basal ganglia;basal ganglionic regions?
thalamus|丘脑|structure|brain|thalamus;thalami;thalamic regions?
caudate|尾状核|structure|brain|caudate nucleus;caudate nuclei;caudate
putamen|壳核|structure|brain|putamen
globus_pallidus|苍白球|structure|brain|globus pallidus;pallidum
internal_capsule|内囊|white_matter_region|brain|internal capsules?
external_capsule|外囊|white_matter_region|brain|external capsules?
corona_radiata|放射冠|white_matter_region|brain|corona radiata
centrum_semiovale|半卵圆中心|white_matter_region|brain|centrum semiovale;centrum semiovales;semioval centers?;semioval centres?
corpus_callosum|胼胝体|white_matter_structure|brain|corpus callosum;callosal
hippocampus|海马|structure|brain|hippocampus;hippocampi;hippocampal
cingulate_gyrus|扣带回|cortical_region|brain|cingulate gyrus;cingulate gyri;cingulate cortex
precentral_gyrus|中央前回|cortical_region|brain|precentral gyrus;precentral gyri
postcentral_gyrus|中央后回|cortical_region|brain|postcentral gyrus;postcentral gyri
brainstem|脑干|structure|brain|brainstem;brain stem
midbrain|中脑|structure|brain|midbrain
pons|脑桥|structure|brain|pons;pontine
medulla|延髓|structure|brain|medulla oblongata
cerebellum|小脑|region|brain|cerebellum;cerebellar hemispheres?;cerebellar regions?
cerebellar_vermis|小脑蚓部|structure|brain|cerebellar vermis;vermis of the cerebellum;vermis
cerebellopontine_angle|桥小脑角区|space|brain|cerebellopontine angle(?: regions?)?;cerebellopontine regions?
cerebral_white_matter|大脑白质|tissue|brain|cerebral white matter;white matter
periventricular_region|脑室周围区|relative_region|brain|periventricular(?: white matter| regions?)?;around the (?:lateral )?ventricles?
subcortical_region|皮层下区|relative_region|brain|subcortical(?: white matter| regions?)?
deep_white_matter|深部白质|tissue_region|brain|deep white matter
cerebral_cortex|大脑皮层|tissue_region|brain|cerebral cortex;cortical regions?
lateral_ventricle|侧脑室|structure|brain|lateral ventricles?
third_ventricle|第三脑室|structure|brain|third ventricle;3rd ventricle
fourth_ventricle|第四脑室|structure|brain|fourth ventricle;4th ventricle
ventricular_system|脑室系统|structure_group|brain|ventricular system;cerebral ventricles?
frontal_horn|侧脑室额角|structure_part|brain|frontal horns?;anterior horns? of the lateral ventricles?
temporal_horn|侧脑室颞角|structure_part|brain|temporal horns?
occipital_horn|侧脑室枕角|structure_part|brain|occipital horns?;posterior horns? of the lateral ventricles?
midline|中线结构|spatial_reference|brain|midline structures?;midline
falx|大脑镰|structure|brain|falx cerebri;falx
tentorium|小脑幕|structure|brain|tentorium cerebelli;tentorium;tentorial
meninges|脑膜|structure_group|brain|meninges;dura mater;dural
anterior_cranial_fossa|前颅窝|space|head|anterior cranial fossa
middle_cranial_fossa|中颅窝|space|head|middle cranial fossa
posterior_cranial_fossa|后颅窝|space|head|posterior cranial fossa
sella|蝶鞍区|region|head|sella turcica;sellar region;suprasellar region
frontal_bone|额骨|bone|head|frontal bone
parietal_bone|顶骨|bone|head|parietal bone
temporal_bone|颞骨|bone|head|temporal bone
occipital_bone|枕骨|bone|head|occipital bone
skull|颅骨|bone_group|head|skull bones?;calvarium;calvarial
skull_base|颅底|bone_region|head|skull base;base of (?:the )?skull
clivus|斜坡|bone_region|head|clivus;clival
petrous_apex|岩尖|bone_region|head|petrous apex;petrous apices
nasopharynx|鼻咽|organ_region|head_neck|nasopharynx;nasopharyngeal (?:cavity|lumen|region)
nasopharyngeal_wall|鼻咽壁|organ_wall|head_neck|nasopharyngeal (?:mucosa|wall|walls)
pharyngeal_recess|咽隐窝|space|head_neck|pharyngeal recess(?:es)?;fossa of rosenm[uü]ller;rosenm[uü]ller(?:'s)? fossa
torus_tubarius|咽鼓管圆枕|structure|head_neck|torus tubarius;tubal torus;tubal tori
eustachian_tube|咽鼓管|structure|head_neck|eustachian tubes?;auditory tubes?
oropharynx|口咽|organ_region|head_neck|oropharynx;oropharyngeal (?:wall|walls|region)
hypopharynx|下咽|organ_region|head_neck|hypopharynx;hypopharyngeal (?:wall|walls|region)
parapharyngeal_space|咽旁间隙|space|head_neck|parapharyngeal (?:fat )?spaces?;parapharyngeal regions?
retropharyngeal_space|咽后间隙|space|head_neck|retropharyngeal spaces?
retropharyngeal_nodes|咽后淋巴结|node_group|head_neck|retropharyngeal (?:lymph )?nodes?;retropharyngeal lymphadenopathy
cervical_nodes|颈部淋巴结|node_group|head_neck|cervical (?:lymph )?nodes?;cervical lymphadenopathy;neck lymph nodes?
supraclavicular_nodes|锁骨上淋巴结|node_group|head_neck|supraclavicular (?:lymph )?nodes?;supraclavicular lymphadenopathy
parotid_gland|腮腺|organ|head_neck|parotid glands?;parotid
submandibular_gland|颌下腺|organ|head_neck|submandibular glands?
thyroid|甲状腺|organ|head_neck|thyroid glands?;thyroid lobes?;thyroid
larynx|喉|organ|head_neck|larynx;laryngeal (?:wall|walls|region)
pyriform_sinus|梨状窝|space|head_neck|pyriform sinus(?:es)?;piriform sinus(?:es)?;pyriform fossae
epiglottis|会厌|structure|head_neck|epiglottis;epiglottic
oral_cavity|口腔|space|head_neck|oral cavity
tongue|舌|organ|head_neck|tongue
palate|腭|structure_group|head_neck|soft palate;hard palate;palate
tonsil|扁桃体|structure|head_neck|palatine tonsils?;tonsils?
masticator_space|咀嚼肌间隙|space|head_neck|masticator spaces?;masticatory spaces?
pterygopalatine_fossa|翼腭窝|space|head_neck|pterygopalatine fossa(?:e)?
infratemporal_fossa|颞下窝|space|head_neck|infratemporal fossa(?:e)?
retromaxillary_space|上颌后间隙|space|head_neck|retromaxillary (?:fat )?spaces?
carotid_space|颈动脉间隙|space|head_neck|carotid spaces?
cavernous_sinus|海绵窦|venous_structure|head|cavernous sinus(?:es)?
maxillary_sinus|上颌窦|air_sinus|head|maxillary sinus(?:es)?
ethmoid_sinus|筛窦|air_sinus|head|ethmoid(?:al)? sinus(?:es)?;ethmoid air cells?
sphenoid_sinus|蝶窦|air_sinus|head|sphenoid(?:al)? sinus(?:es)?
frontal_sinus|额窦|air_sinus|head|frontal sinus(?:es)?
paranasal_sinus|鼻旁窦|air_sinus_group|head|paranasal sinus(?:es)?
nasal_cavity|鼻腔|space|head|nasal cavit(?:y|ies)
mastoid|乳突|bone_region|head|mastoid(?: air cells?| process(?:es)?)?
orbit|眼眶|space|head|orbits?;orbital cavit(?:y|ies)
orbital_apex|眶尖|space|head|orbital apex;orbital apices
mandible|下颌骨|bone|head_neck|mandible;mandibular bone
maxilla|上颌骨|bone|head|maxilla;maxillary bone
longus_capitis|头长肌|muscle|head_neck|longus capitis(?: muscles?)?
longus_colli|颈长肌|muscle|head_neck|longus colli(?: muscles?)?
pterygoid_muscle|翼肌群|muscle_group|head_neck|(?:medial |lateral )?pterygoid muscles?
masseter|咬肌|muscle|head_neck|masseter(?: muscles?)?
sternocleidomastoid|胸锁乳突肌|muscle|head_neck|sternocleidomastoid(?: muscles?)?
internal_carotid_artery|颈内动脉|vessel|head_neck|internal carotid arter(?:y|ies)
internal_jugular_vein|颈内静脉|vessel|head_neck|internal jugular veins?
lung|肺|organ|thorax|lungs?;pulmonary parenchyma;lung fields?
lung_upper_lobe|肺上叶（侧别另存）|lobe|thorax|upper lobes?(?: of (?:the )?(?:left |right )?lungs?)?
lung_middle_lobe|肺中叶（侧别另存）|lobe|thorax|middle lobes?(?: of (?:the )?lungs?)?
lung_lower_lobe|肺下叶（侧别另存）|lobe|thorax|lower lobes?(?: of (?:the )?(?:left |right )?lungs?)?
lingula|肺舌段|organ_part|thorax|lingula;lingular segment
mediastinum|纵隔|region|thorax|mediastinum;mediastinal
anterior_mediastinum|前纵隔|region|thorax|anterior mediastinum;anterior mediastinal
anterosuperior_mediastinum|前上纵隔|region|thorax|anterosuperior mediastinum;anterosuperior mediastinal;anterior superior mediastinum
middle_mediastinum|中纵隔|region|thorax|middle mediastinum;middle mediastinal
posterior_mediastinum|后纵隔|region|thorax|posterior mediastinum;posterior mediastinal
superior_mediastinum|上纵隔|region|thorax|superior mediastinum;superior mediastinal
thymus|胸腺|organ|thorax|thymus;thymic tissue;thymic gland
pericardium|心包|structure|thorax|pericardium;pericardial
pleura|胸膜|structure|thorax|pleura;pleural thickening
pleural_cavity|胸膜腔|space|thorax|pleural cavit(?:y|ies);pleural spaces?;pleural effusions?
trachea|气管|organ|thorax|trachea;tracheal
bronchus|支气管|structure_group|thorax|bronchi;bronchus;bronchial branches?;bronchial
hilum|肺门|region|thorax|pulmonary hilum;pulmonary hila;hilar;hilum of the lung
hilar_nodes|肺门淋巴结|node_group|thorax|hilar (?:lymph )?nodes?;hilar lymphadenopathy
mediastinal_nodes|纵隔淋巴结|node_group|thorax|mediastinal (?:lymph )?nodes?;mediastinal lymphadenopathy
subcarinal_nodes|隆突下淋巴结|node_group|thorax|subcarinal (?:lymph )?nodes?
paratracheal_nodes|气管旁淋巴结|node_group|thorax|paratracheal (?:lymph )?nodes?
aortopulmonary_window|主肺动脉窗|space|thorax|aortopulmonary window
chest_wall|胸壁|region|thorax|chest wall
heart|心脏|organ|thorax|heart;cardiac chambers?
aorta|主动脉|vessel|body|aorta;aortic arch;ascending aorta;descending aorta
pulmonary_artery|肺动脉|vessel|thorax|pulmonary arter(?:y|ies)
vena_cava|腔静脉（需细分）|vessel_group|body|superior vena cava;inferior vena cava
esophagus|食管|organ|body|esophagus;oesophagus;esophageal wall
diaphragm|膈肌|muscle|thorax|diaphragm;diaphragmatic
rib|肋骨|bone_group|thorax|ribs?;costal bones?
sternum|胸骨|bone|thorax|sternum;sternal
spinal_cord|脊髓|structure|body|spinal cord
vertebra|椎骨|bone_group|body|vertebrae;vertebral bodies;vertebral body
thoracic_vertebra|胸椎|bone_group|thorax|thoracic vertebrae;thoracic spine
cervical_vertebra|颈椎|bone_group|head_neck|cervical vertebrae;cervical spine
liver|肝脏|organ|abdomen|liver;hepatic parenchyma;hepatic lesion
hepatic_lobe|肝叶（未细分）|organ_part|abdomen|hepatic lobes?;lobes? of the liver
gallbladder|胆囊|organ|abdomen|gallbladder;gall bladder
intrahepatic_bile_duct|肝内胆管|structure|abdomen|intrahepatic bile ducts?
common_bile_duct|胆总管|structure|abdomen|common bile duct
hepatic_hilum|肝门|region|abdomen|hepatic hilum;porta hepatis
portal_vein|门静脉|vessel|abdomen|portal vein
spleen|脾脏|organ|abdomen|spleen;splenic parenchyma
pancreas|胰腺|organ|abdomen|pancreas;pancreatic parenchyma
kidney|肾脏|organ|abdomen|kidneys?;renal parenchyma
adrenal_gland|肾上腺|organ|abdomen|adrenal glands?;adrenals?
retroperitoneum|腹膜后|region|abdomen|retroperitoneum;retroperitoneal
para_aortic_nodes|主动脉旁淋巴结|node_group|body|para-aortic (?:lymph )?nodes?;paraaortic (?:lymph )?nodes?
axillary_nodes|腋窝淋巴结|node_group|thorax|axillary (?:lymph )?nodes?
'''


def definitions():
    entries = []
    for line in SPEC.strip().splitlines():
        key, zh, kind, scope, patterns = line.split('|', 4)
        entries.append(dict(id=key, name_zh=zh, kind=kind, scope=scope,
                            alias_patterns=patterns.split(';'),
                            segmentation_support='not_verified',
                            provenance='curated anatomical prior; observed usage audited separately'))
    parents = {
        'cerebral_hemisphere':'brain', 'brainstem':'brain', 'cerebellum':'brain',
        'insula':'cerebral_hemisphere', 'basal_ganglia':'cerebral_hemisphere',
        'thalamus':'brain', 'caudate':'basal_ganglia', 'putamen':'basal_ganglia',
        'globus_pallidus':'basal_ganglia', 'midbrain':'brainstem', 'pons':'brainstem',
        'medulla':'brainstem', 'cerebellar_vermis':'cerebellum',
        'lateral_ventricle':'ventricular_system', 'third_ventricle':'ventricular_system',
        'fourth_ventricle':'ventricular_system', 'frontal_horn':'lateral_ventricle',
        'temporal_horn':'lateral_ventricle', 'occipital_horn':'lateral_ventricle',
        'nasopharyngeal_wall':'nasopharynx', 'hepatic_lobe':'liver',
    }
    for e in entries:
        key=e['id']
        if key in ('frontal_lobe','parietal_lobe','temporal_lobe','occipital_lobe'):
            parents[key]='cerebral_hemisphere'
        if key.startswith('lung_'):parents[key]='lung'
        if key.endswith('_mediastinum'):parents[key]='mediastinum'
        if key in ('frontal_bone','parietal_bone','temporal_bone','occipital_bone','skull_base'):
            parents[key]='skull'
        e['parent_id']=parents.get(key)
        e['hierarchy_note']='Lexical/anatomical grouping only; no automatic mask union, overlap exclusion or deep white-matter assignment.'
    assert len({e['id'] for e in entries}) == len(entries)
    return entries


def load_sources():
    paths = [ROOT/'data/brain_mri_5domain/cases.jsonl',
             ROOT/'results/translated_report_audit_20261201/bilingual_review.jsonl']
    rows = []
    audit=json.loads((ROOT/'results/translated_report_audit_20261201/audit.json').read_text(encoding='utf-8'))
    workbook_checks=[]
    for key,record in audit.items():
        if isinstance(record,dict) and 'file' in record:
            path=Path(record['file']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=record['sha256']:
                raise ValueError('Bilingual audit snapshot is stale: '+str(path))
            workbook_checks.append(dict(path=str(path),sha256=digest,unchanged_since_bilingual_audit=True))
    for x in map(json.loads, paths[0].read_text(encoding='utf-8').splitlines()):
        m = re.fullmatch(r'Findings:\s*(.*?)\s*Impression:\s*(.*)', x['report'], re.S|re.I)
        assert m, x['case_id']
        rows.append(dict(dataset='brain_5domain', disease_domain=x['domain'], case_id=x['case_id'],
                         split=x['split'], findings=m[1], impression=m[2], source=str(paths[0])))
    for x in map(json.loads, paths[1].read_text(encoding='utf-8').splitlines()):
        rows.append(dict(dataset=x['domain'], disease_domain=x['domain'], case_id=x['id'],
                         split='unassigned', findings=x['en_findings'], impression=x['en_impression'],
                         source=str(paths[1]), source_excel_row=x['row'],
                         chinese_findings=x['zh_findings'], chinese_impression=x['zh_impression']))
    assert len({(r['dataset'],r['case_id']) for r in rows}) == len(rows)
    return rows, [{'path':str(p), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]+workbook_checks


COMPOUND = re.compile(r'\b(?:frontal|parietal|temporal|occipital|insular)(?:[\s-]+(?:(?:and|or)[\s-]+)?(?:frontal|parietal|temporal|occipital|insular)){1,4}(?:\s+(?:lobes?|regions?))?\b', re.I)
PARTS = {'frontal':'frontal_lobe', 'parietal':'parietal_lobe', 'temporal':'temporal_lobe',
         'occipital':'occipital_lobe', 'insular':'insula'}
COMPOUND_VARIANT=re.compile(r'\b(?:(?:fronto|parieto|temporo|occipito)[- ]?)+(?:frontal|parietal|temporal|occipital|insular)(?:\s+(?:lobes?|regions?))?\b',re.I)
SHARED_HEADS=[
    (r'\bsubmandibular and parotid glands\b',['submandibular_gland','parotid_gland']),
    (r'\bpterygopalatine and infratemporal fossae\b',['pterygopalatine_fossa','infratemporal_fossa']),
    (r'\bethmoid and sphenoid sinus(?:es)?\b',['ethmoid_sinus','sphenoid_sinus']),
    (r'\bmaxillary and ethmoid sinus(?:es)?\b',['maxillary_sinus','ethmoid_sinus']),
    (r'\bhilar or mediastinal lymphadenopathy\b',['hilar_nodes','mediastinal_nodes']),
]


def laterality(text, start, end):
    # Only local explicit modifiers are accepted. Coordinated scope is left unresolved.
    before = text[max(0,start-35):start]
    m = re.search(r'\b(left|right|bilateral|both|either)(?:-sided)?\s*$', before, re.I)
    if m:
        return {'both':'bilateral','either':'either_not_positive_bilateral'}.get(m[1].lower(),m[1].lower())
    after = text[end:end+24]
    m = re.match(r'\s+on the (left|right)\b', after, re.I)
    return m[1].lower() if m else 'unspecified_or_coordination_review'


def extract(text, entries):
    matches = []
    for e in entries:
        for pat in e['alias_patterns']:
            for m in re.finditer(r'\b(?:'+pat+r')\b', text, re.I):
                matches.append(dict(start=m.start(), end=m.end(), concept_ids=[e['id']],
                                    surface=m[0], mapping='lexical_or_context_candidate'))
    # Keep the longest anatomical phrase, not its contained broad parent.
    matches.sort(key=lambda x: (x['start'], -(x['end']-x['start'])))
    kept = []
    for x in matches:
        if any(p['start']<=x['start'] and p['end']>=x['end'] for p in kept):
            continue
        kept.append(x)
    # An anatomical compound maps to multiple structures; do not invent a new organ.
    for m in COMPOUND.finditer(text):
        ids = list(dict.fromkeys(PARTS[w.lower()] for w in re.findall(r'frontal|parietal|temporal|occipital|insular',m[0],re.I)))
        kept = [x for x in kept if not (m.start()<=x['start'] and m.end()>=x['end'])]
        kept.append(dict(start=m.start(),end=m.end(),surface=m[0],concept_ids=ids,mapping='multi_region_compound'))
    for m in COMPOUND_VARIANT.finditer(text):
        roots=re.findall(r'frontal|fronto|parietal|parieto|temporal|temporo|occipital|occipito|insular',m[0],re.I)
        mapped={'fronto':'frontal','parieto':'parietal','temporo':'temporal','occipito':'occipital'}
        ids=list(dict.fromkeys(PARTS[mapped.get(w.lower(),w.lower())] for w in roots))
        kept=[x for x in kept if not(m.start()<=x['start'] and m.end()>=x['end'])]
        kept.append(dict(start=m.start(),end=m.end(),surface=m[0],concept_ids=ids,mapping='multi_region_compound'))
    for pat,ids in SHARED_HEADS:
        for m in re.finditer(pat,text,re.I):
            kept=[x for x in kept if not(m.start()<=x['start'] and m.end()>=x['end'])]
            kept.append(dict(start=m.start(),end=m.end(),surface=m[0],concept_ids=ids,mapping='shared_head_coordination_reference'))
    for x in kept:
        x['laterality'] = laterality(text,x['start'],x['end'])
        x['context'] = text[max(0,x['start']-85):min(len(text),x['end']+100)]
        x['assertion'] = 'not_resolved; may be normal/negated/lesion/effect/adjacent_structure'
        x['relation'] = 'not_resolved'
    return sorted(kept,key=lambda x:x['start'])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    entries = definitions()
    rows,sources = load_sources()
    mentions=[]; per_alias=collections.defaultdict(list); concept_cases=collections.defaultdict(set)
    issues=[]; issue_cases=collections.defaultdict(set)
    def issue(row, category, section, phrase, detail):
        issues.append(dict(dataset=row['dataset'],case_id=row['case_id'],split=row['split'],
                           category=category,section=section,phrase=phrase,detail=detail))
        issue_cases[category].add((row['dataset'],row['case_id']))
    for r in rows:
        for section in ('findings','impression'):
            text=r[section]
            for m in extract(text,entries):
                record={**{k:r[k] for k in ('dataset','case_id','split')},'section':section,**m}
                mentions.append(record)
                for cid in m['concept_ids']:
                    per_alias[cid,m['surface'].lower()].append(record)
                    concept_cases[cid].add((r['dataset'],r['case_id']))
                if m['mapping']=='multi_region_compound':
                    issue(r,'compound_brain_regions',section,m['surface'],'多个脑区；侧别修饰范围需解析，不能视为一种新脑叶。')
                if m['surface'].lower() in ('either','lobe','space'):
                    raise AssertionError('Unsafe bare location extraction')
            patterns = [
                ('bare_lobe_requires_organ',r'\b(?:upper|middle|lower) lobes?\b','暂按胸部语料记候选；必须检查原句器官，不能对所有数据通用。'),
                ('relative_location_not_fixed_organ',r'\b(?:periventricular|subcortical|adjacent to|surrounding|around the lateral ventricles)\b','相对区域或关系词；不是独立固定器官掩膜。'),
                ('nasopharyngeal_wall_requires_anchor',r'\b(?:posterosuperior|lateral|posterior) walls?\b','需从上下文确定所属器官；不要把所有lateral wall都当鼻咽侧壁。'),
                ('morphology_lobulated_not_lobe',r'\blobulat(?:ed|ion|ions)\b','分叶状是形态，不是额叶/肺叶等解剖部位。'),
                ('space_occupying_not_anatomical_space',r'\bspace[- ]occupying\b','占位性是病变描述，不是解剖间隙。'),
                ('cervical_node_level',r'\b(?:levels?|regions?)\s+(?:I{1,3}|IV|V|VI|VII)(?:[ab])?\b','颈淋巴结分区和普通颈部器官不同，需单独支持。'),
                ('coordinated_anatomy_requires_expansion',r'\b(?:submandibular and parotid glands|pterygopalatine and infratemporal fossae|hilar or mediastinal lymphadenopathy|ethmoid and sphenoid sinuses|maxillary and ethmoid sinuses)\b','并列省略共享中心词；词面匹配可能只识别后项，需专门扩展。'),
                ('alternate_compound_notation',r'\b(?:frontoparietal|frontotemporal|parieto[- ]occipital|temporo[- ]occipital|parietal[- ]temporal)\b','跨叶组合的另一种写法，并非拼写错误；须映射多部位并保留侧别作用域。'),
            ]
            for cat,pat,detail in patterns:
                found=list(re.finditer(pat,text,re.I))
                if found:issue(r,cat,section,' | '.join(dict.fromkeys(x[0] for x in found)),detail)
        if r['dataset']=='thymoma' and re.search(r'颅脑|脑室|脑干|脑回|小脑',r.get('chinese_findings','')):
            issue(r,'brain_content_in_thorax_report','findings',r['findings'][:200],'胸部队列报告含脑部检查内容；检查影像覆盖，不自动删除。')
        if r['dataset']=='brain_5domain' and all(re.sub(r'\W','',r[s].lower()) in ('none','') for s in ('findings','impression')):
            issue(r,'empty_semantic_report','both',r['findings']+' / '+r['impression'],'字符串非空但无有效报告内容。')
    # Aliases are catalogued, not silently rewritten in the original references.
    aliases=[]
    for (cid,surface), found in sorted(per_alias.items()):
        cases={(x['dataset'],x['case_id']) for x in found}
        aliases.append(dict(concept_id=cid,observed_surface=surface,mentions=len(found),cases=len(cases),
                            brain_train_cases=len({x['case_id'] for x in found if x['dataset']=='brain_5domain' and x['split']=='train'}),
                            datasets=dict(collections.Counter(x['dataset'] for x in found)),
                            examples=[{k:x[k] for k in ('dataset','case_id','section','context')} for x in found[:3]]))
    for e in entries:
        evidence=[a for a in aliases if a['concept_id']==e['id']]
        e['observed_case_count']=len(concept_cases[e['id']])
        e['observed_aliases']=[a['observed_surface'] for a in evidence]
        e['brain_training_observed_aliases']=[a['observed_surface'] for a in evidence if a['brain_train_cases']]
        e['needs_context_review']=e['id'] in {'lung_upper_lobe','lung_middle_lobe','lung_lower_lobe','sella','meninges','pleural_cavity','liver','hilum','mastoid','thyroid'}
    lexicon=dict(version='anatomy-v0.1-review',sources=sources,concepts=entries,
                 attributes={'laterality':['left','right','bilateral','unspecified'],
                             'relations':['located_in','overlaps','adjacent_to','compresses','displaces','extends_into','unknown']},
                 policy={'status':'candidate dictionary; no model-support or segmentation validation performed',
                         'scope':'anatomical structures and spaces; disease, morphology, severity are separate attributes',
                         'laterality':'Not encoded in concept id; coordinated scope requires review.',
                         'hierarchy':'Brain lobe / gyrus / tissue / relative-region distinctions retained; no automatic deep-WM lobe assignment.',
                         'holdout':'All splits used for descriptive audit only. Never use case-specific reference locations as inference queries.',
                         'training_export':'brain_training_aliases.json contains only alias observations from 702 training records. Canonical names remain curated prior.',
                         'private_data':'233 thymoma and 805 NPC records have no frozen split here; exploratory inventory only.',
                         'assertions':'Mention does not imply lesion, positive finding, invasion, or true anatomical overlap.'})
    def save(name,value):
        (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    save('anatomy_lexicon.json',lexicon)
    save('observed_aliases.json',aliases)
    save('brain_training_aliases.json',dict(version='v0.1-training-only',case_count=702,
        concepts=[dict(id=e['id'],name_zh=e['name_zh'],observed_training_aliases=e['brain_training_observed_aliases'],
                       segmentation_support='not_verified') for e in entries if e['brain_training_observed_aliases']],
        notice='Vocabulary only. Occurrences are not positive lesion labels; no case-specific reference supplied at inference.'))
    for filename,items in [('mentions.jsonl',mentions),('review_candidates.jsonl',issues)]:
        (OUT/filename).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items),encoding='utf-8')
    counts=collections.Counter(r['dataset'] for r in rows)
    summary=dict(records=dict(counts),total_records=len(rows),brain_splits=dict(collections.Counter(r['split'] for r in rows if r['dataset']=='brain_5domain')),
                 curated_concepts=len(entries),observed_concepts=sum(bool(e['observed_case_count']) for e in entries),
                 observed_alias_mappings=len(aliases),extracted_mentions=len(mentions),
                 review_categories={k:dict(records=len(v),by_dataset=dict(collections.Counter(d for d,c in v))) for k,v in sorted(issue_cases.items())},
                 warning='Lexical candidate screening; not exhaustive NLP, clinical error rate, or segmentation accuracy. Shared heads/coordination can be missed.')
    save('summary.json',summary)
    # Preserve contexts for arbitrary candidates missed by the curated matching rules.
    unknown=collections.defaultdict(list)
    pattern=re.compile(r'\b(?:[a-z]+[ -]){0,2}(?:lobes?|gyrus|gyri|fossa[e]?|spaces?|walls?|sinus(?:es)?|nuclei)\b',re.I)
    for r in rows:
        for section in ('findings','impression'):
            text=r[section];covered=extract(text,entries)
            for m in pattern.finditer(text):
                # Candidate prefixes include laterality/determiners; test whether its
                # anatomical head is already covered, not whether the prefix is too.
                if not any(x['start']<m.end()<=x['end'] for x in covered) and not re.match(r'^no (?:internal )?space$',m[0],re.I):
                    unknown[m[0].lower()].append(dict(dataset=r['dataset'],case_id=r['case_id'],section=section,
                                                     context=text[max(0,m.start()-45):m.end()+65]))
    save('unresolved_phrase_candidates.json',[dict(phrase=k,mentions=len(v),examples=v[:3]) for k,v in sorted(unknown.items(),key=lambda kv:-len(kv[1]))])
    esc=lambda s:html.escape(str(s))
    def table(headers,body):
        return '<table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in body)+'</tbody></table>'
    body='<h1>解剖词表与部位表达审计</h1><p>范围：脑部五域995条、胸腺瘤233条、鼻咽癌805条，共2033条参考报告记录。原始报告未改动。私有报告读取自12月1日既有中英审计副本，已校验两份源工作簿SHA256未变化。</p>'
    body+='<p>本文件是候选词表与词面筛查，不是临床错误判定或模型分割支持清单。正常描述、否定描述、受压结构也会提及部位；不得全部视作病灶位置。</p>'
    body+='<h2>统计</h2>'+table(['项目','数量'],[(k,v) for k,v in summary.items() if isinstance(v,int)])
    body+='<h2>需要处理的表达</h2>'+table(['类别','涉及报告记录数（各类可重叠）','分数据集'],[(k,v['records'],json.dumps(v['by_dataset'],ensure_ascii=False)) for k,v in summary['review_categories'].items()])
    body+='<h2>使用边界</h2><p>训练报告整理候选词表并冻结；验证、测试只做覆盖审计，不能读取某例参考报告中的真实位置作为该例查询。脑部训练专用别名见brain_training_aliases.json。私有报告尚无固定划分。模型支持状态均为not_verified。</p><p>额叶≠额骨；脑叶≠肺叶≠甲状腺叶；海绵窦≠鼻旁窦；分叶状≠解剖分叶；占位性中的space≠咽旁间隙。脑室受压、周围水肿、邻近关系不能自动作为肿瘤所在地。并列句左右侧作用域暂不强行传播。</p>'
    body+='<h2>标准概念（含尚未观测到的预置项）</h2>'+table(['ID','中文','类型','范围','提及病例记录数','观测别名（最多8项）'],[(e['id'],e['name_zh'],e['kind'],e['scope'],e['observed_case_count'],'; '.join(e['observed_aliases'][:8])) for e in entries])
    body+='<h2>待复核实例（每类最多4条）</h2>'
    for category in summary['review_categories']:
        examples=[x for x in issues if x['category']==category][:4]
        body+='<h3>'+esc(category)+'</h3>'+table(['数据集','病例','段落','原表达','原因'],[(x['dataset'],x['case_id'],x['section'],x['phrase'],x['detail']) for x in examples])
    body+='<h2>来源</h2>'+table(['文件','SHA256'],[(x['path'],x['sha256']) for x in sources])
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>解剖词表与部位表达审计</title><style>body{font-family:SimSun,"宋体",serif;max-width:1400px;margin:28px auto;line-height:1.6;color:#111}table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14px}td,th{border:1px solid #555;padding:7px;text-align:left;vertical-align:top;overflow-wrap:anywhere}h1{font-size:26px}h2{font-size:21px}h3{font-size:17px}</style>'+body+'</html>'
    (OUT/'解剖词表与部位表达审计.html').write_text(document,encoding='utf-8')
    assert sum(counts.values())==2033
    assert summary['brain_splits']=={'train':702,'val':94,'test':199}
    row_lookup={(r['dataset'],r['case_id']):r for r in rows}
    assert all(m['surface']==row_lookup[m['dataset'],m['case_id']][m['section']][m['start']:m['end']] for m in mentions)
    assert all(cid in {e['id'] for e in entries} for m in mentions for cid in m['concept_ids'])
    assert all(e['parent_id'] is None or e['parent_id'] in {x['id'] for x in entries} for e in entries)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
