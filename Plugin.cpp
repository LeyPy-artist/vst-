#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

constexpr int N = 10;
static const char* ids[N]   = {"hpf","presence","air","thresh","ratio","deess","drive","delay","reverb","out"};
static const char* names[N] = {"Low cut Hz","Presence dB","Air dB","Comp thresh","Comp ratio","De-ess","Drive","Delay","Reverb","Output dB"};
static const float lo[N] = {20,-6,-6,-48,1,0,0,0,0,-12};
static const float hi[N] = {250,9,9,0,10,1,1,0.6f,0.6f,12};

struct Preset { const char* name; float v[N]; float delayMs; };
// Starting points by ear/style, NOT the artists' real settings
static const Preset presets[] = {
    {"Nextime style",   {100, 3, 4, -22, 4, 0.5f, 0.15f, 0.15f, 0.22f, 0}, 180},
    {"Madk1d style",    {120, 2, 5, -24, 5, 0.6f, 0.20f, 0.25f, 0.28f, 0}, 330},
    {"Toxis style",     {130, 5, 3, -28, 6, 0.6f, 0.45f, 0.10f, 0.08f, -2}, 220},
    {"Sqwoz Bab style", { 90, 4, 2, -24, 5, 0.4f, 0.25f, 0.07f, 0.08f, 0}, 110},
};
constexpr int numPresets = 4;

class Proc : public juce::AudioProcessor {
public:
    juce::AudioProcessorValueTreeState state { *this, nullptr, "P", layout() };
    std::atomic<int> current { 0 };
    std::atomic<bool> failed { false };
    juce::AudioBuffer<float> dry;

    static juce::AudioProcessorValueTreeState::ParameterLayout layout() {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        for (int i = 0; i < N; ++i)
            l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{ids[i], 1}, names[i],
                  juce::NormalisableRange<float>(lo[i], hi[i]), presets[0].v[i]));
        return l;
    }
    float get(int i) { return state.getRawParameterValue(ids[i])->load(); }

    using Filter = juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, juce::dsp::IIR::Coefficients<float>>;
    Filter hp, pres, air;
    juce::dsp::Compressor<float> comp, deess;
    juce::dsp::LinkwitzRileyFilter<float> split;
    juce::dsp::DelayLine<float> delay;
    juce::dsp::Reverb reverb;
    double sr = 44100;

    void update() {
        using C = juce::dsp::IIR::ArrayCoefficients<float>;
        auto gain = [](float db) { return juce::Decibels::decibelsToGain(db); };
        *hp.state   = C::makeHighPass(sr, get(0));
        *pres.state = C::makePeakFilter(sr, 3500.0f, 0.8f, gain(get(1)));
        *air.state  = C::makeHighShelf(sr, 10000.0f, 0.7f, gain(get(2)));
        comp.setThreshold(get(3)); comp.setRatio(get(4));
        deess.setThreshold(-20.0f - 20.0f * get(5)); deess.setRatio(1.0f + 5.0f * get(5));
        juce::dsp::Reverb::Parameters p;
        p.roomSize = 0.55f; p.damping = 0.5f; p.width = 1.0f;
        p.dryLevel = 0.5f; p.wetLevel = get(8) * 0.33f;
        reverb.setParameters(p);
    }

    void prepareToPlay(double rate, int block) override {
        sr = rate;
        juce::dsp::ProcessSpec s { rate, (juce::uint32) block, 2 };
        update();
        hp.prepare(s); pres.prepare(s); air.prepare(s);
        comp.prepare(s); comp.setAttack(5.0f); comp.setRelease(90.0f);
        deess.prepare(s); deess.setAttack(1.0f); deess.setRelease(50.0f);
        split.prepare(s); split.setCutoffFrequency(6000.0f);
        delay.setMaximumDelayInSamples((int) rate);
        delay.prepare(s);
        reverb.prepare(s);
        dry.setSize(2, block);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        return b.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        dry.makeCopyOf(buf, true);
        const float inPeak = buf.getMagnitude(0, buf.getNumSamples());
        update();
        juce::dsp::AudioBlock<float> block(buf);
        juce::dsp::ProcessContextReplacing<float> ctx(block);
        hp.process(ctx); pres.process(ctx); air.process(ctx);

        const float drive = 1.0f + 6.0f * get(6), mix = get(7);
        const float time = (float) (presets[current.load()].delayMs * 0.001 * sr);
        for (int ch = 0; ch < buf.getNumChannels(); ++ch) {
            auto* d = buf.getWritePointer(ch);
            for (int n = 0; n < buf.getNumSamples(); ++n) {
                float x = comp.processSample(ch, d[n]), low, high;
                split.processSample(ch, x, low, high);
                x = low + deess.processSample(ch, high);
                if (get(6) > 0.001f) x = std::tanh(drive * x) / std::sqrt(drive);
                const float echo = delay.popSample(ch, time);
                delay.pushSample(ch, x + echo * 0.3f);
                d[n] = x + echo * mix;
            }
        }
        reverb.process(ctx);
        buf.applyGain(juce::Decibels::decibelsToGain(get(9)));

        bool finite = true;
        for (int ch = 0; ch < buf.getNumChannels(); ++ch)
            for (int n = 0; n < buf.getNumSamples(); ++n)
                finite = finite && std::isfinite(buf.getSample(ch, n));
        failed = ! finite || (inPeak > 0.001f && buf.getMagnitude(0, buf.getNumSamples()) < 1.0e-6f);
        if (failed) {
            buf.makeCopyOf(dry, true);
            hp.reset(); pres.reset(); air.reset(); comp.reset(); deess.reset();
            split.reset(); delay.reset(); reverb.reset();
        }
    }

    int getNumPrograms() override { return numPresets; }
    int getCurrentProgram() override { return current; }
    const juce::String getProgramName(int i) override { return presets[i].name; }
    void changeProgramName(int, const juce::String&) override {}
    void setCurrentProgram(int i) override {
        if (i < 0 || i >= numPresets || i == current) return;
        load(i);
    }
    void load(int i) {
        current = i;
        for (int k = 0; k < N; ++k) {
            auto* p = state.getParameter(ids[k]);
            p->setValueNotifyingHost(p->convertTo0to1(presets[i].v[k]));
        }
    }

    void getStateInformation(juce::MemoryBlock& m) override {
        auto t = state.copyState();
        t.setProperty("preset", current.load(), nullptr);
        if (auto xml = t.createXml()) copyXmlToBinary(*xml, m);
    }
    void setStateInformation(const void* data, int size) override {
        if (auto xml = getXmlFromBinary(data, size)) {
            auto t = juce::ValueTree::fromXml(*xml);
            current = juce::jlimit(0, numPresets - 1, (int) t.getProperty("preset", 0));
            state.replaceState(t);
        }
    }

    const juce::String getName() const override { return "Vocal Presets"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
};

static const juce::uint32 accent[numPresets] = {0xffffb347, 0xff9b6bff, 0xffff4d5e, 0xff3fd2c7};
static const char* photo[numPresets] = {"nextime", "madk1d", "toxis", "sqwoz"};

struct Card : juce::Button {
    juce::Image img; juce::Colour col;
    Card(int i) : juce::Button(presets[i].name), col(accent[i]) {
        auto dir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("VocalPresets");
        for (auto ext : {".jpg", ".png", ".jpeg"}) {
            auto f = dir.getChildFile(juce::String(photo[i]) + ext);
            if (f.existsAsFile()) { img = juce::ImageFileFormat::loadFrom(f); break; }
        }
    }
    void paintButton(juce::Graphics& g, bool over, bool) override {
        auto r = getLocalBounds().toFloat().reduced(3);
        juce::Path clip; clip.addRoundedRectangle(r, 12);
        {
            juce::Graphics::ScopedSaveState save(g);
            g.reduceClipRegion(clip);
            g.setGradientFill({col.darker(0.3f), r.getX(), r.getY(), juce::Colour(0xff15151d), r.getRight(), r.getBottom(), false});
            g.fillRect(r);
            if (img.isValid()) g.drawImage(img, r, juce::RectanglePlacement::fillDestination);
            if (!getToggleState() && !over) g.fillAll(juce::Colours::black.withAlpha(0.45f));
            g.setColour(juce::Colours::black.withAlpha(0.65f));
            g.fillRect(r.withTrimmedTop(r.getHeight() - 30));
        }
        g.setColour(juce::Colours::white);
        g.setFont(15.0f);
        g.drawText(getName().upToFirstOccurrenceOf(" style", false, false),
                   r.withTrimmedTop(r.getHeight() - 30), juce::Justification::centred);
        if (getToggleState()) { g.setColour(col); g.strokePath(clip, juce::PathStrokeType(3.5f)); }
    }
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer {
    Proc& proc;
    juce::OwnedArray<Card> cards;
    juce::Slider knobs[N];
    juce::Label labels[N];
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> att[N];
    int shown = -1;
    bool warned = false;
public:
    Editor(Proc& p) : AudioProcessorEditor(p), proc(p) {
        for (int i = 0; i < numPresets; ++i) {
            auto* c = cards.add(new Card(i));
            c->onClick = [this, i] { proc.load(i); timerCallback(); };
            addAndMakeVisible(c);
        }
        for (int i = 0; i < N; ++i) {
            knobs[i].setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            knobs[i].setTextBoxStyle(juce::Slider::TextBoxBelow, false, 70, 18);
            att[i] = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(proc.state, ids[i], knobs[i]);
            knobs[i].setNumDecimalPlacesToDisplay(2);
            labels[i].setText(names[i], juce::dontSendNotification);
            labels[i].setJustificationType(juce::Justification::centred);
            addAndMakeVisible(knobs[i]); addAndMakeVisible(labels[i]);
        }
        setSize(600, 470);
        timerCallback();
        startTimerHz(10);
    }
    void timerCallback() override {
        const int now = proc.current;
        if (warned != proc.failed.load()) { warned = proc.failed; repaint(); }
        if (now == shown) return;
        shown = now;
        for (int i = 0; i < numPresets; ++i) cards[i]->setToggleState(i == now, juce::dontSendNotification);
        for (auto& k : knobs) k.setColour(juce::Slider::rotarySliderFillColourId, juce::Colour(accent[now]));
        repaint();
    }
    void paint(juce::Graphics& g) override {
        const juce::Colour c(accent[proc.current.load()]);
        g.setGradientFill({c.withMultipliedBrightness(0.35f), 0, 0, juce::Colour(0xff101016), 0, 300, false});
        g.fillAll();
        if (warned) {
            g.setColour(juce::Colours::orange);
            g.drawText("DSP error: dry signal", getLocalBounds().removeFromBottom(18), juce::Justification::centred);
        }
    }
    void resized() override {
        for (int i = 0; i < numPresets; ++i) cards[i]->setBounds(12 + i * 144, 12, 144, 180);
        for (int i = 0; i < N; ++i) {
            int x = 15 + (i % 5) * 114, y = 208 + (i / 5) * 125;
            labels[i].setBounds(x, y, 114, 20);
            knobs[i].setBounds(x, y + 20, 114, 100);
        }
    }
};

juce::AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
return;
