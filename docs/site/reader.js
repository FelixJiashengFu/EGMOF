const gallery = document.querySelector('.paper-gallery');
const figureLinks = Array.from(gallery.querySelectorAll('.fig-list a'));
const plates = Array.from(gallery.querySelectorAll('.plate'));

function selectFigure(hash) {
  const selected = plates.find(plate => '#' + plate.id === hash);
  if (!selected) return;
  for (const plate of plates) plate.hidden = plate !== selected;
  for (const link of figureLinks) {
    if (link.hash === hash) link.setAttribute('aria-current', 'true');
    else link.removeAttribute('aria-current');
  }
}

gallery.classList.add('gallery-enhanced');
selectFigure(plates.some(plate => '#' + plate.id === location.hash) ? location.hash : '#fig-1');
for (const link of figureLinks) {
  link.addEventListener('click', () => selectFigure(link.hash));
}
window.addEventListener('hashchange', () => selectFigure(location.hash));

const control = document.getElementById('weight');
const weightValue = document.getElementById('weight-value');
const firstScore = document.getElementById('score-a');
const secondScore = document.getElementById('score-b');
const result = document.getElementById('winner');

// Integer numerator over 10,000 keeps the exact tie at 50% deterministic.
function updateScores() {
  const firstPercent = Number(control.value);
  const secondPercent = 100 - firstPercent;
  const scoreA = (firstPercent * 4 + secondPercent * 100) / 10000;
  const scoreB = (firstPercent * 100 + secondPercent * 4) / 10000;
  const best = Math.min(scoreA, scoreB);
  const chosen = scoreA <= scoreB ? 'A' : 'B';
  weightValue.textContent = (firstPercent / 100).toFixed(2);
  firstScore.value = scoreA.toFixed(3);
  secondScore.value = scoreB.toFixed(3);
  if (scoreA === scoreB) {
    result.textContent = '两者同分 0.520。按候选顺序取 A，误差超过阈值，本组淘汰。';
  } else if (best >= 0.5) {
    result.textContent = '候选 ' + chosen + ' 排名靠前，误差仍达到阈值，本组淘汰。';
  } else {
    result.textContent = '保留候选 ' + chosen + '，其误差 ' + best.toFixed(3) + ' 小于 0.5。';
  }
}
control.disabled = false;
control.addEventListener('input', updateScores);
updateScores();
