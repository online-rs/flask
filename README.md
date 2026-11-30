# Advogado Online

Site estático e ultrarrápido (HTML + CSS + JS puro, sem frameworks, ~75 KB no total) para advocacia online em:

- **Trabalhista**: calculadora de rescisão (aviso prévio proporcional, 13º, férias, multa do FGTS), direitos e checklist de documentos.
- **Divórcio amigável**: teste "pode ser em cartório?", etapas e checklist.
- **Inventário amigável**: teste "pode ser em cartório?", prazos/custos e checklist.
- **Atendimento**: formulário de triagem que abre o WhatsApp com a mensagem pronta (nada é armazenado).

## Configurar

Edite o bloco `SITE` no topo de `assets/site.js` (nome, OAB, WhatsApp, e-mail).

## Rodar localmente

```bash
python3 -m http.server 8000
```

## Publicar

O workflow `.github/workflows/static.yml` publica no GitHub Pages a cada push no `master`
(ative em Settings → Pages → Source: GitHub Actions). Também funciona em Vercel, Netlify ou qualquer hospedagem estática.
