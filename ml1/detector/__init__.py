{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "3430d394",
   "metadata": {},
   "outputs": [
    {
     "ename": "ImportError",
     "evalue": "attempted relative import with no known parent package",
     "output_type": "error",
     "traceback": [
      "\u001b[31m---------------------------------------------------------------------------\u001b[39m",
      "\u001b[31mImportError\u001b[39m                               Traceback (most recent call last)",
      "\u001b[36mCell\u001b[39m\u001b[36m \u001b[39m\u001b[32mIn[3]\u001b[39m\u001b[32m, line 1\u001b[39m\n\u001b[32m----> \u001b[39m\u001b[32m1\u001b[39m \u001b[38;5;28;01mfrom\u001b[39;00m .fusion \u001b[38;5;28;01mimport\u001b[39;00m compare_pair, compare_all\n\u001b[32m      2\u001b[39m \n\u001b[32m      3\u001b[39m __all__ = [\u001b[33m\"compare_pair\"\u001b[39m, \u001b[33m\"compare_all\"\u001b[39m]\n",
      "\u001b[31mImportError\u001b[39m: attempted relative import with no known parent package"
     ]
    }
   ],
   "source": [
    "from .fusion import compare_pair, compare_all\n",
    "\n",
    "__all__ = [\"compare_pair\", \"compare_all\"]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "b98ff0dd",
   "metadata": {},
   "outputs": [],
   "source": [
    "\"\"\"Normalisation helpers shared by the detection layers.\"\"\"\n",
    "import io\n",
    "import keyword\n",
    "import tokenize\n",
    "\n",
    "# Names we keep as-is because renaming them would hide real structure\n",
    "_KEEP = set(keyword.kwlist) | {\n",
    "    \"print\", \"input\", \"range\", \"len\", \"int\", \"str\", \"float\", \"list\", \"dict\",\n",
    "    \"set\", \"tuple\", \"map\", \"sum\", \"min\", \"max\", \"sorted\", \"enumerate\", \"zip\",\n",
    "    \"abs\", \"append\", \"split\", \"join\", \"open\", \"self\", \"main\",\n",
    "}\n",
    "\n",
    "\n",
    "def normalize_tokens(code: str) -> list[str]:\n",
    "    \"\"\"Comments/indentation dropped; identifiers -> ID, numbers -> NUM, strings -> STR.\"\"\"\n",
    "    tokens: list[str] = []\n",
    "    try:\n",
    "        gen = tokenize.generate_tokens(io.StringIO(code).readline)\n",
    "        for tok in gen:\n",
    "            ttype, text = tok.type, tok.string\n",
    "            if ttype in (\n",
    "                tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,\n",
    "                tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,\n",
    "                tokenize.ENCODING,\n",
    "            ):\n",
    "                continue\n",
    "            if ttype == tokenize.NAME:\n",
    "                tokens.append(text if text in _KEEP else \"ID\")\n",
    "            elif ttype == tokenize.NUMBER:\n",
    "                tokens.append(\"NUM\")\n",
    "            elif ttype == tokenize.STRING:\n",
    "                tokens.append(\"STR\")\n",
    "            else:\n",
    "                tokens.append(text)\n",
    "    except (tokenize.TokenError, IndentationError, SyntaxError):\n",
    "        tokens = code.split()  # broken files still get compared\n",
    "    return tokens\n",
    "\n",
    "\n",
    "def ngrams(seq: list, n: int) -> set[tuple]:\n",
    "    if len(seq) < n:\n",
    "        return {tuple(seq)} if seq else set()\n",
    "    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}\n",
    "\n",
    "\n",
    "def jaccard(a: set, b: set) -> float:\n",
    "    if not a and not b:\n",
    "        return 0.0\n",
    "    return len(a & b) / len(a | b)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "89bce71a",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.14"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
