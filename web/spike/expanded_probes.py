"""Deterministic quote-decision probes; never changes grounding logic."""
from grounding import find_quote, supported, verify_answer, verify_extraction
from test_grounding import PAGES, QUOTE


def run_probes(calls):
    from rapidfuzz import fuzz
    variants = [('exact', QUOTE)]
    seen = {QUOTE}
    for i, char in enumerate(QUOTE):
        if char.isspace():
            continue
        for tag, quote in [('substitution', QUOTE[:i] + 'x' + QUOTE[i+1:]),
                           ('deletion', QUOTE[:i] + QUOTE[i+1:]),
                           ('insertion', QUOTE[:i] + 'x' + QUOTE[i:])]:
            if quote not in seen:
                seen.add(quote)
                variants.append((tag, quote))
    for count in (1, 2, 3):
        chars = list(QUOTE)
        for index in (4, 10, 18)[:count]:
            chars[index] = 'x'
        variants.append((f'{count}-character-typo', ''.join(chars)))
    variants.extend([
        ('swapped-words', QUOTE.replace('The model', 'model The', 1)),
        ('inserted-not', QUOTE.replace('was trained', 'was not trained', 1)),
        ('number-changed', 'The proposed model reached an accuracy of 99.66% on the held-out test set.'),
        ('number-exact', 'The proposed model reached an accuracy of 91.66% on the held-out test set.')])
    cases = [(tag, quote, PAGES, hint) for tag, quote in variants for hint in (None, 1, 2)]
    for cut in range(15, len(QUOTE)-15, 5):
        cases.append(('cross-page', QUOTE, [(71, QUOTE[:cut]), (72, QUOTE[cut:])], None))
    negative = QUOTE.replace('was trained', 'was not trained', 1)
    cases.extend([('negated-source', QUOTE, [(1, negative)], None),
                  ('negated-exact', negative, [(1, negative)], None)])
    # Repeated identical near-match windows create tied candidates >=92.
    # Confirm both candidates' actual scores; then test find_quote on the full repeated page.
    ties = []
    for i in (4, 10, 18, 28, 40):
        altered = QUOTE[:i] + 'x' + QUOTE[i+1:]
        left = fuzz.partial_ratio_alignment(altered.lower(), QUOTE.lower())
        right = fuzz.partial_ratio_alignment(altered.lower(), QUOTE.lower())
        if altered != QUOTE and left and right and left.score == right.score and left.score >= 92:
            ties.append({'index': i, 'left': list(left), 'right': list(right)})
            cases.append(('high-score-repeated-tie', altered, [(81, QUOTE+' Separator. '+QUOTE)], None))
    results = []
    for index, (tag, quote, pages, hint) in enumerate(cases):
        sources = [text for _, text in pages]
        row = {'id': index, 'tag': tag, 'hint': hint,
               'findQuote': find_quote(quote, pages, hint),
               'supported': supported(quote, sources)}
        if index % 25 == 0 or tag == 'high-score-repeated-tie':
            row['extraction'] = verify_extraction({'Results': [{'claim': quote, 'quote': quote, 'page': hint}]}, pages)
            row['answer'] = verify_answer(quote+' [E1].', {'E1': ' '.join(sources)}, 1)
        results.append(row)
    if len(results) < 500 or not ties:
        raise RuntimeError(f'Insufficient coverage: {len(results)} probes, {len(ties)} high-score ties')
    return {'count': len(results), 'highScoreRepeatedTieProbes': len(ties), 'ties': ties, 'results': results}
