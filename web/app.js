"use strict";
const $ = (id) => document.getElementById(id);
let actual = null;      // conversación abierta
let generando = null;   // AbortController mientras responde
let listo = false;

function crear(etiqueta, clase, texto) {
  const e = document.createElement(etiqueta);
  if (clase) e.className = clase;
  if (texto !== undefined) e.textContent = texto;
  return e;
}

// --- Formato de las respuestas -------------------------------------------
// Se construye con nodos de texto, nunca con innerHTML: lo que escribe el
// modelo no puede ejecutarse como código en la página.

function enLinea(destino, texto) {
  for (const parte of texto.split(/(`[^`]+`|\*\*[^*]+\*\*)/)) {
    if (/^`[^`]+`$/.test(parte)) destino.append(crear("code", "", parte.slice(1, -1)));
    else if (/^\*\*[^*]+\*\*$/.test(parte)) destino.append(crear("strong", "", parte.slice(2, -2)));
    else if (parte) destino.append(parte);
  }
}

function bloqueCodigo(lenguaje, codigo) {
  const caja = crear("div", "codigo"), barra = crear("div"), pre = crear("pre");
  const copiar = crear("button", "", "Copiar");
  copiar.type = "button";
  copiar.addEventListener("click", async () => {
    await navigator.clipboard.writeText(codigo);
    copiar.textContent = "Copiado";
    setTimeout(() => { copiar.textContent = "Copiar"; }, 1500);
  });
  barra.append(crear("span", "", lenguaje || "texto"), copiar);
  pre.append(crear("code", "", codigo));
  caja.append(barra, pre);
  return caja;
}

function formatear(texto) {
  const salida = document.createDocumentFragment();
  const lineas = texto.split("\n");
  let parrafo = [], lista = null;
  const cerrar = () => {
    if (parrafo.length) { const p = crear("p"); enLinea(p, parrafo.join("\n")); p.style.whiteSpace = "pre-wrap"; salida.append(p); }
    parrafo = []; lista = null;
  };
  for (let i = 0; i < lineas.length; i++) {
    const l = lineas[i];
    let m;
    if ((m = l.match(/^\s*(`{3,})\s*([\w+#.-]*)/))) {
      cerrar();
      const codigo = [];
      while (++i < lineas.length && !lineas[i].trim().startsWith(m[1])) codigo.push(lineas[i]);
      salida.append(bloqueCodigo(m[2], codigo.join("\n")));
    } else if ((m = l.match(/^#{1,6}\s+(.*)/))) {
      cerrar();
      const h = crear("h3"); enLinea(h, m[1]); salida.append(h);
    } else if ((m = l.match(/^\s*(?:([-*])|(\d+)[.)])\s+(.*)/))) {
      const tipo = m[1] ? "UL" : "OL";
      if (!lista || lista.tagName !== tipo) {
        cerrar();
        lista = crear(tipo);
        if (m[2]) lista.start = Number(m[2]);
        salida.append(lista);
      }
      const li = crear("li"); enLinea(li, m[3]); lista.append(li);
    } else if (!l.trim()) {
      cerrar();
    } else {
      if (lista) cerrar();
      parrafo.push(l);
    }
  }
  cerrar();
  return salida;
}

// --- Mensajes -------------------------------------------------------------

function pintarRespuesta(caja, texto, pensamiento, enCurso) {
  const abierto = caja.querySelector("details")?.open;
  caja.replaceChildren();
  if (pensamiento) {
    const d = crear("details"); d.open = Boolean(abierto);
    d.append(crear("summary", "", enCurso && !texto ? "Pensando…" : "Lo que ha pensado"), pensamiento);
    caja.append(d);
  }
  caja.append(formatear(texto));
  if (enCurso && !texto && !pensamiento) caja.append(crear("p", "nota", "Leyendo tu mensaje…"));
}

function anadir(rol, texto = "", pensamiento = "") {
  $("mensajes").querySelector(".vacio")?.remove();
  const caja = crear("div", rol);
  if (rol === "user") caja.textContent = texto;
  else pintarRespuesta(caja, texto, pensamiento, false);
  $("mensajes").append(caja);
  return caja;
}

const alFinal = () => { const m = $("mensajes"); return m.scrollHeight - m.scrollTop - m.clientHeight < 80; };
const bajar = () => { $("mensajes").scrollTop = $("mensajes").scrollHeight; };

// --- Conversaciones ---------------------------------------------------------

async function pedir(ruta, opciones) {
  const r = await fetch(ruta, opciones);
  const datos = await r.json();
  if (!r.ok) throw new Error(datos.error);
  return datos;
}

async function cargarLista() {
  const filas = (await pedir("/api/conversaciones")).map((c) => {
    const fila = crear("div", "fila" + (c.id === actual ? " activa" : ""));
    const abrir = crear("button", "abrir", c.titulo), borrar = crear("button", "borrar", "✕");
    abrir.title = c.titulo;
    abrir.addEventListener("click", () => abrirConversacion(c.id));
    borrar.setAttribute("aria-label", "Borrar " + c.titulo);
    // Dos pulsaciones para borrar, porque no se puede recuperar.
    borrar.addEventListener("click", async () => {
      if (borrar.textContent === "✕") {
        borrar.textContent = "¿Borrar?";
        setTimeout(() => { borrar.textContent = "✕"; }, 3000);
        return;
      }
      if (c.id === actual) nueva();
      await pedir("/api/conversaciones/" + c.id, { method: "DELETE" });
      cargarLista();
    });
    fila.append(abrir, borrar);
    return fila;
  });
  $("lista").replaceChildren(...filas);
}

function nueva() {
  generando?.abort();
  actual = null;
  $("mensajes").replaceChildren(crear("div", "vacio", "¿Qué quieres hacer?"));
  document.body.classList.remove("abierto");
  cargarLista();
  $("texto").focus();
}

async function abrirConversacion(id) {
  generando?.abort();
  actual = id;
  const mensajes = await pedir("/api/conversaciones/" + id);
  if (actual !== id) return;
  $("mensajes").replaceChildren();
  for (const m of mensajes) anadir(m.rol, m.texto, m.pensamiento);
  document.body.classList.remove("abierto");
  bajar();
  cargarLista();
}

async function enviar(texto) {
  const control = generando = new AbortController();
  botones();
  anadir("user", texto);
  const caja = anadir("assistant");
  let respuesta = "", pensamiento = "", pendiente = false, nota = "", error = "";
  const pintar = () => {
    pendiente = false;
    const seguir = alFinal();
    pintarRespuesta(caja, respuesta, pensamiento, generando === control);
    if (nota) caja.append(crear("p", "nota", nota));
    if (error) caja.append(crear("p", "error", error));
    if (seguir) bajar();
  };
  pintar();
  bajar();
  try {
    const r = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: control.signal,
      body: JSON.stringify({ conversacion: actual, texto, pensar: $("pensar").checked }),
    });
    if (!r.ok) throw new Error((await r.json()).error);
    const lector = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let resto = "";
    for (;;) {
      const { value, done } = await lector.read();
      if (done) break;
      const lineas = (resto + value).split("\n");
      resto = lineas.pop();
      for (const { tipo, valor } of lineas.map((l) => JSON.parse(l))) {
        if (tipo === "conversacion") { if (generando === control) actual = valor; cargarLista(); }
        else if (tipo === "texto") respuesta += valor;
        else if (tipo === "pensamiento") pensamiento += valor;
        else if (tipo === "error") error = valor;
        else if (tipo === "datos") {
          nota = [valor.tokens_s && valor.tokens_s + " tokens/s", valor.cortada && "Respuesta cortada por longitud. Escribe «sigue» para continuar."].filter(Boolean).join(" · ");
        }
      }
      if (!pendiente) { pendiente = true; requestAnimationFrame(pintar); }
    }
  } catch (e) {
    if (e.name === "AbortError") nota = "Parada.";
    else error = e.message || "Se ha perdido la conexión con NewAI.";
  }
  if (generando === control) generando = null;
  pintar();
  botones();
  cargarLista();
}

// --- Controles --------------------------------------------------------------

function botones() {
  $("enviar").textContent = generando ? "Parar" : "Enviar";
  $("enviar").disabled = !generando && !listo;
}

async function vigilar() {
  let estado = "sin conexión";
  try {
    const d = await pedir("/api/estado");
    estado = d.estado;
    $("nombre").textContent = document.title = d.nombre;
  } catch { /* el programa está cerrado */ }
  listo = estado === "listo";
  $("estado").textContent = {
    listo: "Lista. Todo se queda en tu ordenador.",
    cargando: "Cargando el modelo. Puede tardar un par de minutos…",
    error: "El motor se ha cerrado. El motivo está en datos/motor.log.",
    apagado: "El motor está apagado. Vuelve a abrir NewAI.",
  }[estado] || "NewAI está cerrada. Vuelve a abrirla.";
  botones();
  setTimeout(vigilar, listo ? 10000 : 2000);
}

function ajustar() { const t = $("texto"); t.style.height = "auto"; t.style.height = t.scrollHeight + "px"; }

$("formulario").addEventListener("submit", (e) => {
  e.preventDefault();
  if (generando) return generando.abort();
  const texto = $("texto").value.trim();
  if (!texto || !listo) return;
  $("texto").value = "";
  ajustar();
  enviar(texto);
});
$("texto").addEventListener("input", ajustar);
$("texto").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!generando) $("formulario").requestSubmit();
  }
});
$("nueva").addEventListener("click", nueva);
$("menu").addEventListener("click", () => document.body.classList.toggle("abierto"));
nueva();
vigilar();
