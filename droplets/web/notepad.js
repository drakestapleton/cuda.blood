// SPDX-License-Identifier: MIT
// Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
const page = document.getElementById('page');
page.value = localStorage.getItem('page') || '';
page.oninput = () => localStorage.setItem('page', page.value);
document.getElementById('clear').onclick = () => { page.value = ''; page.oninput(); page.focus(); };
