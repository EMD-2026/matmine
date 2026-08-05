import copy
from typing import Self

from lxml import etree

class ElsevierXMLParser:
    elsevier_ns = {
        'prism': 'http://prismstandard.org/namespaces/basic/2.0/',
        'dc': 'http://purl.org/dc/elements/1.1/',
        'ce': 'http://www.elsevier.com/xml/common/dtd',
        'xocs': 'http://www.elsevier.com/xml/xocs/dtd'
    }

    # table structure attributes to preserve
    KEEP_ATTRS = frozenset({'cols', 'colname', 'colnum', 'namest', 'nameend', 'morerows'})

    def __init__(self, root: etree._Element) -> None:
        self.publisher: str = ''
        self.doi: str = ''
        self.title: str = ''
        self.cover_date: str = ''
        self.description: str = ''
        self.abstracts: list[str] = []
        self.keywords: list[str] = []
        self.figures: list[str] = []
        self.tables: list[str] = []
        self.textboxes: list[str] = []
        self.nomenclature: str = ''
        self.paras: list[str] = []
        self.rawtext: str = ''
        self.references: list[str] = []

        self._parse(root)

    @classmethod
    def from_file(cls, xml_path: str) -> Self:
        return cls(etree.parse(xml_path).getroot())

    @classmethod
    def from_string(cls, xml_content: str | bytes) -> Self:
        if isinstance(xml_content, str):
            xml_content = xml_content.encode('utf-8')
        return cls(etree.fromstring(xml_content))

    def _to_clean_xml(self, elem: etree._Element) -> str:
        """Serialize with local tag names only, keeping only KEEP_ATTRS."""
        clone = copy.deepcopy(elem)
        clone.tail = None
        etree.strip_elements(clone, etree.Comment, etree.PI, with_tail=False)

        for el in clone.iter():
            el.tag = etree.QName(el).localname
            kept = {
                (etree.QName(k).localname if k.startswith('{') else k): v
                for k, v in el.attrib.items()
            }
            el.attrib.clear()
            el.attrib.update({k: v for k, v in kept.items() if k in self.KEEP_ATTRS})

        etree.cleanup_namespaces(clone)
        return etree.tostring(clone, encoding='unicode', with_tail=False).strip()

    def _find_topmost(self, root: etree._Element, tag: str) -> list[etree._Element]:
        """ce:<tag> elements having no same-local-named ancestor in any namespace."""
        return root.xpath(
            f'.//ce:{tag}[not(ancestor::*[local-name()="{tag}"])]',
            namespaces=self.elsevier_ns
        )

    def _text_of(self, root: etree._Element, path: str) -> str:
        elem = root.find(path, namespaces=self.elsevier_ns)
        return ''.join(elem.itertext()).strip() if elem is not None else ''

    def _xml_of(self, root: etree._Element, path: str) -> str:
        elem = root.find(path, namespaces=self.elsevier_ns)
        return self._to_clean_xml(elem) if elem is not None else ''

    def _collect(self, root: etree._Element, tag: str) -> list[str]:
        return [self._to_clean_xml(e) for e in self._find_topmost(root, tag)]

    def _collect_paras(self, root: etree._Element) -> list[str]:
        paras = []
        for elem in self._find_topmost(root, 'para'):
            # a directly preceding section-title is prepended to keep section context
            prev = elem.xpath('preceding-sibling::*[1][local-name()="section-title"]')
            paras.append(''.join(self._to_clean_xml(e) for e in (*prev, elem)))
        return paras

    def _parse_elsevier(self, root: etree._Element) -> None:
        self.doi = self._text_of(root, './/prism:doi').lower()
        self.title = self._text_of(root, './/dc:title') or self._text_of(root, './/ce:dochead/ce:textfn')
        self.cover_date = self._text_of(root, './/prism:coverDate')
        self.rawtext = self._text_of(root, './/xocs:rawtext')

        self.description = self._xml_of(root, './/dc:description')
        self.nomenclature = self._xml_of(root, './/ce:nomenclature')

        self.abstracts = self._collect(root, 'abstract-sec')
        self.keywords = self._collect(root, 'keywords')
        self.figures = self._collect(root, 'figure')
        self.tables = self._collect(root, 'table')
        self.textboxes = self._collect(root, 'textbox')
        self.references = self._collect(root, 'bib-reference')
        self.paras = self._collect_paras(root)

    def _detect_publisher(self, root: etree._Element) -> str:
        if 'elsevier' in root.tag.lower():
            return 'elsevier'
        raise ValueError("Publisher not found!")

    def _parse(self, root: etree._Element) -> None:
        self.publisher = self._detect_publisher(root)

        if self.publisher == 'elsevier':
            self._parse_elsevier(root)
        else:
            raise ValueError(f"Unsupported publisher: {self.publisher}")

    def _split_rawtext(self) -> list[str]:
        merged_paragraphs: list[str] = []
        for p in self.rawtext.split('.  '):
            # merge while either side holds fewer than 3 sentences
            if merged_paragraphs and (
                merged_paragraphs[-1].count('. ') < 3 or p.count('. ') < 3
            ):
                merged_paragraphs[-1] += '. ' + p
            else:
                merged_paragraphs.append(p)

        if not merged_paragraphs:
            return []
        return [p.strip() + '.' for p in merged_paragraphs[:-1]] + [merged_paragraphs[-1].strip()]

    def extract_text(self, merge: bool = False) -> list[str] | str:
        if self.rawtext:
            txts = self._split_rawtext()
        else:
            txts = [self.title]
            if self.nomenclature:
                txts.append(self.nomenclature)
            txts += self.abstracts or [self.description]
            txts += self.textboxes + self.paras + self.figures + self.tables

        return '\n\n'.join(txts) if merge else txts