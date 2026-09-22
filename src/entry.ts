if (new URLSearchParams(location.search).get('controls') === '1') void import('./controller');
else if (new URLSearchParams(location.search).get('dancer') === '2') void import('./companion');
else void import('./main');
