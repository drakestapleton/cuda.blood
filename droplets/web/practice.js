// SPDX-License-Identifier: MIT
// Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
const $=i=>document.getElementById(i);
function add(){const v=$('note').value.trim();if(!v)return;const li=document.createElement('li');li.textContent=v;$('list').append(li);$('note').value='';}
$('add').onclick=add;
$('note').onkeydown=e=>{if(e.key==='Enter')add();};
$('tog').onclick=()=>{const on=$('lamp').classList.toggle('on');$('tog').textContent=on?'Turn lamp off':'Turn lamp on';};
$('plus').onclick=()=>{$('count').textContent=+$('count').textContent+1;};
$('del').onclick=()=>{$('list').innerHTML='';};
