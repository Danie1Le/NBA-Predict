jest.mock('./generated/liveRecord.json', () => require('./liveRecordFixture.json'), { virtual: true });
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

// A browser looks for a link's #fragment only while the page loads, so the
// README's #live-record must be on the page when the script ends (#68).
test("the sections are on the page as soon as its script has run, so a link's #fragment can be scrolled to", () => {
  document.body.innerHTML = '<div id="root"></div>';

  require('./index');

  expect(document.getElementById('live-record')).toBeInTheDocument();
});
