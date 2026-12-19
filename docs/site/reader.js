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

let winnerTimer = null;

// Integer numerator over 10,000 keeps the exact tie at 50% deterministic.
function updateScores(immediate = false) {
  const firstPercent = Number(control.value);
  const secondPercent = 100 - firstPercent;
  const firstWeight = (firstPercent / 100).toFixed(2);
  const secondWeight = (secondPercent / 100).toFixed(2);
  const scoreA = (firstPercent * 4 + secondPercent * 100) / 10000;
  const scoreB = (firstPercent * 100 + secondPercent * 4) / 10000;
  const best = Math.min(scoreA, scoreB);
  const chosen = scoreA <= scoreB ? 'A' : 'B';
  weightValue.textContent = firstWeight;
  control.setAttribute('aria-valuetext', '第一项权重 ' + firstWeight + '，第二项权重 ' + secondWeight);
  firstScore.textContent = scoreA.toFixed(3);
  secondScore.textContent = scoreB.toFixed(3);

  let statusText;
  if (scoreA === scoreB) {
    statusText = '两者同分 0.520。按候选顺序取 A，误差超过阈值，本组淘汰。';
  } else if (best >= 0.5) {
    statusText = '候选 ' + chosen + ' 排名靠前，误差仍达到阈值，本组淘汰。';
  } else {
    statusText = '保留候选 ' + chosen + '，其误差 ' + best.toFixed(3) + ' 小于 0.5。';
  }

  if (winnerTimer !== null) {
    window.clearTimeout(winnerTimer);
    winnerTimer = null;
  }
  if (immediate) {
    result.textContent = statusText;
  } else {
    winnerTimer = window.setTimeout(() => {
      winnerTimer = null;
      result.textContent = statusText;
    }, 250);
  }
}
control.disabled = false;
control.addEventListener('input', () => updateScores(false));
control.addEventListener('change', () => updateScores(true));
updateScores(true);
